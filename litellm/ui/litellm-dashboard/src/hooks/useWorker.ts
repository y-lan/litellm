"use client";

import { useState, useCallback } from "react";
import { switchToWorkerUrl, WorkerInfo } from "@/components/networking";
import { useUIConfig } from "@/app/(dashboard)/hooks/uiConfig/useUIConfig";
import { clearTokenCookies } from "@/utils/cookieUtils";
import { clearStoredReturnUrl, getLoginUrl } from "@/utils/returnUrlUtils";
import { uiHref } from "@/utils/uiHref";
import {
  getActiveWorkerToken,
  isWorkerNavigationPending,
  isWorkerRouteInvalidated,
  readWorkerSessions,
  readWorkerStorage,
  SELECTED_WORKER_KEY,
  setOutgoingWorker,
  workerSessionRequest,
  WORKER_URL_KEY,
  writeWorkerSessions,
  writeWorkerStorage,
} from "@/utils/workerSessions";

interface UseWorkerReturn {
  isControlPlane: boolean;
  workers: WorkerInfo[];
  selectedWorkerId: string | null;
  selectedWorker: WorkerInfo | null;
  selectWorker: (workerId: string) => void;
  disconnectFromWorker: () => void;
  switchWorker: (workerId: string) => Promise<void>;
}

export const useWorker = (): UseWorkerReturn => {
  const { data: uiConfig, refetch } = useUIConfig();
  const isControlPlane = uiConfig?.is_control_plane ?? false;
  const workers: WorkerInfo[] = uiConfig?.workers ?? [];

  const [selectedWorkerId, setSelectedWorkerId] = useState<string | null>(() => {
    return readWorkerStorage(SELECTED_WORKER_KEY);
  });

  const selectedWorker = workers.find((w) => w.worker_id === selectedWorkerId) ?? null;

  const selectWorker = useCallback(
    (workerId: string) => {
      const worker = workers.find((w) => w.worker_id === workerId);
      if (!worker) return;
      setSelectedWorkerId(workerId);
      writeWorkerStorage(SELECTED_WORKER_KEY, workerId);
      switchToWorkerUrl(worker.url);
    },
    [workers],
  );

  const disconnectFromWorker = useCallback(() => {
    setSelectedWorkerId(null);
    writeWorkerStorage(SELECTED_WORKER_KEY, null);
    switchToWorkerUrl(null);
  }, []);

  const getRegisteredUrl = async (workerId: string) => {
    const registry = await refetch();
    if (!registry.isSuccess || !registry.data.is_control_plane) return undefined;
    return registry.data.workers?.find((worker) => worker.worker_id === workerId)?.url;
  };

  const switchWorker = async (workerId: string) => {
    const destination = workers.find((w) => w.worker_id === workerId);
    const sourceId = readWorkerStorage(SELECTED_WORKER_KEY);
    if (!destination || isWorkerNavigationPending() || isWorkerRouteInvalidated()) return;
    if (workerId === sourceId) {
      await getRegisteredUrl(workerId);
      return;
    }
    const sourceUrl = readWorkerStorage(WORKER_URL_KEY);
    const sourceToken = getActiveWorkerToken();
    const saved = readWorkerSessions().get(workerId);
    const registeredUrl = saved ? await getRegisteredUrl(workerId) : undefined;
    if (isWorkerRouteInvalidated()) return;
    const valid = saved && saved.url === registeredUrl && (await workerSessionRequest(saved, "validate"));
    if (sourceId !== readWorkerStorage(SELECTED_WORKER_KEY)) return;
    if (sourceUrl !== readWorkerStorage(WORKER_URL_KEY) || sourceToken !== getActiveWorkerToken()) return;
    const sessions = readWorkerSessions();
    const current = sessions.get(workerId);
    if (current?.token !== saved?.token || current?.url !== saved?.url) return;
    clearTokenCookies(true);
    clearStoredReturnUrl();
    setOutgoingWorker({ token: sourceToken });
    if (valid && saved) {
      writeWorkerStorage(SELECTED_WORKER_KEY, workerId);
      writeWorkerStorage(WORKER_URL_KEY, saved.url);
      window.location.assign(uiHref(""));
      return;
    }
    sessions.delete(workerId);
    writeWorkerSessions(sessions);
    writeWorkerStorage(SELECTED_WORKER_KEY, null);
    writeWorkerStorage(WORKER_URL_KEY, null);
    window.location.assign(`${getLoginUrl()}?worker=${encodeURIComponent(workerId)}`);
  };

  return {
    isControlPlane,
    workers,
    selectedWorkerId,
    selectedWorker,
    selectWorker,
    disconnectFromWorker,
    switchWorker,
  };
};
