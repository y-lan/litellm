//! The `optional_pre_call_checks` the core runs itself. A host runs the ones [`core_runs`] leaves
//! out, and a host that runs them all leaves [`PreCallChecks`] empty, so no check runs twice.
//!
//! Each check is up to three stages, one function each in the check's own file, that
//! [`PreCallChecks`] dispatches by `match` in config order. `admit` runs on the picked deployment
//! and may refuse it, and `settle` runs once the attempt's outcome is known. A check lacking a
//! stage has no arm for it.

mod enforce_model_rate_limits;

use std::{sync::Arc, time::SystemTime};

use litellm_router_types::OptionalPreCallCheck;
use serde::Deserialize;

use crate::{cache::RouterCache, error::Error, registry::Deployment};

/// The `optional_pre_call_checks` entries the core runs itself, in the order listed.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(from = "Vec<OptionalPreCallCheck>")]
pub struct PreCallChecks {
    listed: Arc<[OptionalPreCallCheck]>,
    rate_limits: Arc<enforce_model_rate_limits::Warned>,
}

/// What admitting an attempt took, which its `settle` stage settles.
#[derive(Debug, Default)]
pub(crate) struct Admitted {
    rate_limited: enforce_model_rate_limits::Charged,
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
}

/// Whether the core has stages for `check`. A host runs the ones it does not.
pub fn core_runs(check: &OptionalPreCallCheck) -> bool {
    use OptionalPreCallCheck::*;
    match check {
        EnforceModelRateLimits => true,
        PromptCaching
        | RouterBudgetLimiting
        | ResponsesApiDeploymentCheck
        | DeploymentAffinity
        | SessionAffinity
        | ForwardClientHeadersByModelGroup
        | EncryptedContentAffinity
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

    /// `async_pre_call_check` on the picked deployment. The first refusal ends the attempt.
    pub(crate) async fn admit(
        &self,
        cache: &impl RouterCache,
        deployment: &Deployment,
        now: SystemTime,
    ) -> Result<Admitted, Error> {
        let mut admitted = Admitted::default();
        for check in self.listed.iter() {
            #[expect(clippy::single_match, reason = "one arm per check with an admit stage")]
            match check {
                OptionalPreCallCheck::EnforceModelRateLimits => {
                    admitted.rate_limited =
                        enforce_model_rate_limits::admit(cache, deployment, &self.rate_limits, now)
                            .await?;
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
