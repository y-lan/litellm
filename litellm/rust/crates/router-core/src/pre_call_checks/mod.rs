//! The `optional_pre_call_checks` the core runs itself. A host runs the ones [`core_runs`] leaves
//! out, and a host that runs them all leaves [`PreCallChecks`] empty, so no check runs twice.
//!
//! Each check is up to three stages, one function each in the check's own file, that
//! [`PreCallChecks`] dispatches by `match` in config order. `filter` narrows the candidates before
//! the pick, `admit` runs on the picked deployment and may refuse it, and `settle` runs once the
//! attempt's outcome is known. A check lacking a stage has no arm for it.

mod encrypted_content_affinity;
mod enforce_model_rate_limits;

pub use enforce_model_rate_limits::{IoReservation, Taken};

use std::{sync::Arc, time::SystemTime};

use litellm_router_types::OptionalPreCallCheck;
use serde::Deserialize;

use crate::{
    cache::RouterCache,
    error::Error,
    host::{IoTokenFacts, IoUsage},
    registry::Deployment,
};

/// The `optional_pre_call_checks` entries the core runs itself, in the order listed.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(from = "Vec<OptionalPreCallCheck>")]
pub struct PreCallChecks {
    listed: Arc<[OptionalPreCallCheck]>,
    rate_limits: Arc<enforce_model_rate_limits::Warned>,
}

/// What the host knows of a request that a check's `filter` stage reads.
pub(crate) struct FilterFacts {
    /// A new Responses websocket's first turn, in input tokens on each candidate's tokenizer;
    /// `None` for any other request.
    pub(crate) turn_tokens: Option<Vec<u64>>,
}

/// The candidates the checks' `filter` stages kept.
pub(crate) struct Filtered {
    pub(crate) kept: Vec<Arc<Deployment>>,
}

/// What a check's `admit` stage admits.
pub(crate) enum Admission<'a> {
    /// An attempt on the picked deployment, with the host's io token facts when it reserves them.
    Attempt(Option<&'a IoTokenFacts>),
    /// A later turn on a Responses websocket already open on the deployment.
    Turn { input_tokens: u64 },
}

/// What admitting an attempt took, which its `settle` stage settles.
#[derive(Debug, Default)]
pub(crate) struct Admitted {
    rate_limited: enforce_model_rate_limits::Admitted,
}

impl Admitted {
    /// What admitting an attempt took when it held `reservation` alone, as a deferred stream's
    /// host hands it back once the stream's usage is known.
    pub(crate) fn reserved(reservation: IoReservation) -> Self {
        Self {
            rate_limited: enforce_model_rate_limits::Admitted::reserved(reservation),
        }
    }

    /// The `itpm`/`otpm` reservation the attempt holds, which a host whose attempt is cancelled
    /// hands back itself.
    pub(crate) fn io_reservation(&self) -> Option<&IoReservation> {
        self.rate_limited.io.as_ref()
    }
}

/// What an attempt's `settle` stage settles.
pub(crate) enum Settled<'a> {
    /// The tokens a success used, or the ones the provider billed for an answer the attempt
    /// failed on, as their log reports them (`async_log_success_event`, `async_log_failure_event`).
    Logged {
        deployment: &'a Deployment,
        total_tokens: u64,
    },
    /// An attempt that never reached the provider: everything admitting it took goes back.
    Unsent(&'a Admitted),
    /// An attempt that reached the provider, on the tokens it `used`: `None` when the host read
    /// none, which keeps what it reserved.
    Ended {
        admitted: &'a Admitted,
        used: Option<IoUsage>,
    },
}

/// Whether the core has stages for `check`. A host runs the ones it does not.
pub fn core_runs(check: &OptionalPreCallCheck) -> bool {
    use OptionalPreCallCheck::*;
    match check {
        EnforceModelRateLimits | EncryptedContentAffinity => true,
        PromptCaching
        | RouterBudgetLimiting
        | ResponsesApiDeploymentCheck
        | DeploymentAffinity
        | SessionAffinity
        | ForwardClientHeadersByModelGroup
        | Other(_) => false,
    }
}

impl From<Vec<OptionalPreCallCheck>> for PreCallChecks {
    fn from(listed: Vec<OptionalPreCallCheck>) -> Self {
        Self::of(&listed)
    }
}

impl PreCallChecks {
    pub fn of(listed: &[OptionalPreCallCheck]) -> Self {
        Self {
            listed: listed
                .iter()
                .filter(|check| core_runs(check))
                .cloned()
                .collect(),
            rate_limits: Arc::default(),
        }
    }

    /// Whether any check has a `filter` stage, and so needs the host's [`FilterFacts`].
    pub(crate) fn filters(&self) -> bool {
        self.listed.iter().any(|check| {
            matches!(
                check,
                OptionalPreCallCheck::EnforceModelRateLimits
                    | OptionalPreCallCheck::EncryptedContentAffinity
            )
        })
    }

    /// Each check's `filter` stage, before the pick.
    pub(crate) async fn filter(
        &self,
        cache: &impl RouterCache,
        candidates: Vec<Arc<Deployment>>,
        facts: &FilterFacts,
        now: SystemTime,
    ) -> Filtered {
        let mut kept = candidates;
        for check in self.listed.iter() {
            match check {
                OptionalPreCallCheck::EnforceModelRateLimits => {
                    kept = enforce_model_rate_limits::filter(cache, kept, facts, now).await;
                }
                OptionalPreCallCheck::EncryptedContentAffinity => {
                    kept = encrypted_content_affinity::filter(kept);
                }
                _ => {}
            }
        }
        Filtered { kept }
    }

    /// Whether an attempt on `deployment` reserves from its `itpm`/`otpm` windows, and so needs
    /// the host's [`IoTokenFacts`].
    pub(crate) fn reserves_io_tokens(&self, deployment: &Deployment) -> bool {
        self.listed.iter().any(|check| match check {
            OptionalPreCallCheck::EnforceModelRateLimits => {
                enforce_model_rate_limits::reserves_io_tokens(deployment)
            }
            _ => false,
        })
    }

    /// Each check's `admit` stage on the picked deployment. The first refusal ends the attempt,
    /// and hands back what the checks before it took.
    pub(crate) async fn admit(
        &self,
        cache: &impl RouterCache,
        deployment: &Deployment,
        admission: Admission<'_>,
        now: SystemTime,
    ) -> Result<Admitted, Error> {
        let mut admitted = Admitted::default();
        for check in self.listed.iter() {
            #[expect(clippy::single_match, reason = "one arm per check with an admit stage")]
            match check {
                OptionalPreCallCheck::EnforceModelRateLimits => {
                    match enforce_model_rate_limits::admit(
                        cache,
                        deployment,
                        &self.rate_limits,
                        &admission,
                        now,
                    )
                    .await
                    {
                        Ok(rate_limited) => admitted.rate_limited = rate_limited,
                        Err(refusal) => {
                            self.settle(cache, Settled::Unsent(&admitted), now).await;
                            return Err(refusal);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(admitted)
    }

    /// Each check's `settle` stage.
    pub(crate) async fn settle(
        &self,
        cache: &impl RouterCache,
        settled: Settled<'_>,
        now: SystemTime,
    ) {
        for check in self.listed.iter() {
            #[expect(clippy::single_match, reason = "one arm per check with a settle stage")]
            match check {
                OptionalPreCallCheck::EnforceModelRateLimits => {
                    enforce_model_rate_limits::settle(cache, &settled, now).await;
                }
                _ => {}
            }
        }
    }
}
