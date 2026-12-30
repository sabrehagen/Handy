import React, { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { commands, type LocalApiStatus } from "@/bindings";
import { notify } from "@/stores/noticeStore";
import { useSettings } from "../../hooks/useSettings";
import { isComposingKeyEvent } from "../../lib/utils/keyboard";
import { Button } from "../ui/Button";
import { Input } from "../ui/Input";
import { SettingContainer } from "../ui/SettingContainer";
import { ToggleSwitch } from "../ui/ToggleSwitch";

interface LocalApiSettingsProps {
  descriptionMode?: "inline" | "tooltip";
  grouped?: boolean;
}

const DEFAULT_LOCAL_API_PORT = 8178;
const MIN_LOCAL_API_PORT = 1024;
const MAX_LOCAL_API_PORT = 65535;

export const LocalApiSettings: React.FC<LocalApiSettingsProps> = React.memo(
  ({ descriptionMode = "tooltip", grouped = false }) => {
    const { t } = useTranslation();
    const { getSetting, updateSetting, isUpdating } = useSettings();

    const enabled = getSetting("local_api_enabled") ?? false;
    const port = getSetting("local_api_port") ?? DEFAULT_LOCAL_API_PORT;
    const lowPriorityAgents =
      getSetting("local_api_low_priority_user_agents") ?? [];

    const [portDraft, setPortDraft] = useState(String(port));
    const [newAgent, setNewAgent] = useState("");
    const [status, setStatus] = useState<LocalApiStatus | null>(null);
    const [copied, setCopied] = useState(false);

    useEffect(() => {
      setPortDraft(String(port));
    }, [port]);

    const refreshStatus = useCallback(async () => {
      try {
        const nextStatus = await commands.getLocalApiStatus();
        setStatus(nextStatus);
      } catch {
        // Ignore transient status fetch failures.
      }
    }, []);

    useEffect(() => {
      void refreshStatus();
    }, [enabled, port, refreshStatus]);

    const handleToggle = async (nextEnabled: boolean) => {
      try {
        await updateSetting("local_api_enabled", nextEnabled);
      } finally {
        await refreshStatus();
      }
    };

    const handleCommitPort = async () => {
      const parsed = parseInt(portDraft.trim(), 10);
      if (
        Number.isNaN(parsed) ||
        parsed < MIN_LOCAL_API_PORT ||
        parsed > MAX_LOCAL_API_PORT
      ) {
        setPortDraft(String(port));
        notify({
          title: t("settings.advanced.localApi.port.invalid", {
            min: MIN_LOCAL_API_PORT,
            max: MAX_LOCAL_API_PORT,
          }),
        });
        return;
      }
      if (parsed === port) {
        return;
      }
      try {
        await updateSetting("local_api_port", parsed);
      } catch {
        setPortDraft(String(port));
      } finally {
        await refreshStatus();
      }
    };

    const handlePortKeyDown = (e: React.KeyboardEvent) => {
      if (isComposingKeyEvent(e.nativeEvent)) return;
      if (e.key === "Enter") {
        e.preventDefault();
        void handleCommitPort();
      }
    };

    const normalizedAgent = newAgent.trim();

    const handleAddAgent = () => {
      if (!normalizedAgent || normalizedAgent.length > 100) {
        return;
      }
      if (
        lowPriorityAgents.some(
          (existing) =>
            existing.toLowerCase() === normalizedAgent.toLowerCase(),
        )
      ) {
        notify({
          title: t(
            "settings.advanced.localApi.lowPriorityUserAgents.duplicate",
            {
              agent: normalizedAgent,
            },
          ),
        });
        return;
      }
      void updateSetting("local_api_low_priority_user_agents", [
        ...lowPriorityAgents,
        normalizedAgent,
      ]);
      setNewAgent("");
    };

    const handleRemoveAgent = (agentToRemove: string) => {
      void updateSetting(
        "local_api_low_priority_user_agents",
        lowPriorityAgents.filter((agent) => agent !== agentToRemove),
      );
    };

    const handleAgentKeyDown = (e: React.KeyboardEvent) => {
      if (isComposingKeyEvent(e.nativeEvent)) return;
      if (e.key === "Enter") {
        e.preventDefault();
        handleAddAgent();
      }
    };

    const endpointUrl = status?.base_url ?? `http://127.0.0.1:${port}`;

    const handleCopyEndpoint = async () => {
      try {
        await navigator.clipboard.writeText(endpointUrl);
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1500);
      } catch {
        notify({
          title: t("settings.advanced.localApi.endpoint.copyError"),
        });
      }
    };

    return (
      <>
        <ToggleSwitch
          checked={enabled}
          onChange={handleToggle}
          isUpdating={isUpdating("local_api_enabled")}
          label={t("settings.advanced.localApi.enabled.label")}
          description={t("settings.advanced.localApi.enabled.description")}
          descriptionMode={descriptionMode}
          grouped={grouped}
        />

        {enabled && (
          <>
            <SettingContainer
              title={t("settings.advanced.localApi.endpoint.title")}
              description={t("settings.advanced.localApi.endpoint.description")}
              descriptionMode={descriptionMode}
              grouped={grouped}
            >
              <div className="flex items-center gap-2">
                <code className="text-xs font-mono px-2 py-1 rounded bg-background-ui/60 text-text">
                  {endpointUrl}
                </code>
                <Button
                  onClick={handleCopyEndpoint}
                  variant="secondary"
                  size="sm"
                >
                  {copied
                    ? t("settings.advanced.localApi.endpoint.copied")
                    : t("settings.advanced.localApi.endpoint.copy")}
                </Button>
              </div>
            </SettingContainer>

            {status?.error && (
              <div className="px-4 py-2 text-xs text-red-500">
                {status.error}
              </div>
            )}

            <SettingContainer
              title={t("settings.advanced.localApi.port.title")}
              description={t("settings.advanced.localApi.port.description")}
              descriptionMode={descriptionMode}
              grouped={grouped}
            >
              <Input
                type="number"
                min={MIN_LOCAL_API_PORT}
                max={MAX_LOCAL_API_PORT}
                value={portDraft}
                onChange={(e) => setPortDraft(e.target.value)}
                onBlur={() => void handleCommitPort()}
                onKeyDown={handlePortKeyDown}
                disabled={isUpdating("local_api_port")}
                variant="compact"
                className="w-24"
              />
            </SettingContainer>

            <SettingContainer
              title={t(
                "settings.advanced.localApi.lowPriorityUserAgents.title",
              )}
              description={t(
                "settings.advanced.localApi.lowPriorityUserAgents.description",
              )}
              descriptionMode={descriptionMode}
              grouped={grouped}
            >
              <div className="flex items-center gap-2">
                <Input
                  type="text"
                  className="max-w-44"
                  value={newAgent}
                  onChange={(e) => setNewAgent(e.target.value)}
                  onKeyDown={handleAgentKeyDown}
                  placeholder={t(
                    "settings.advanced.localApi.lowPriorityUserAgents.placeholder",
                  )}
                  variant="compact"
                  disabled={isUpdating("local_api_low_priority_user_agents")}
                />
                <Button
                  onClick={handleAddAgent}
                  disabled={
                    !normalizedAgent ||
                    normalizedAgent.length > 100 ||
                    isUpdating("local_api_low_priority_user_agents")
                  }
                  variant="primary"
                  size="md"
                >
                  {t("settings.advanced.localApi.lowPriorityUserAgents.add")}
                </Button>
              </div>
            </SettingContainer>

            {lowPriorityAgents.length > 0 && (
              <div
                className={`px-4 p-2 ${grouped ? "" : "rounded-lg border border-line"} flex flex-wrap gap-1`}
              >
                {lowPriorityAgents.map((agent) => (
                  <Button
                    key={agent}
                    onClick={() => handleRemoveAgent(agent)}
                    disabled={isUpdating("local_api_low_priority_user_agents")}
                    variant="secondary"
                    size="sm"
                    className="inline-flex items-center gap-1 cursor-pointer"
                    aria-label={t(
                      "settings.advanced.localApi.lowPriorityUserAgents.remove",
                      { agent },
                    )}
                  >
                    <span>{agent}</span>
                    <svg
                      className="w-3 h-3"
                      fill="none"
                      stroke="currentColor"
                      viewBox="0 0 24 24"
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth={2}
                        d="M6 18L18 6M6 6l12 12"
                      />
                    </svg>
                  </Button>
                ))}
              </div>
            )}
          </>
        )}
      </>
    );
  },
);
