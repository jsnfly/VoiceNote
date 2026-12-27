import type { ExtensionAPI, AgentToolResult, BeforeProviderRequestEvent, MessageUpdateEvent } from "@earendil-works/pi-coding-agent";
import { Type, type Static } from "typebox";

const LEVELS = ["off", "on"] as const;
// Muse's lowest supported effort is "low". Without an explicit effort it defaults to "xhigh".
const ON_LEVEL = "medium";

const Params = Type.Object({
	level: Type.Optional(Type.String({ description: `Thinking mode: ${LEVELS.join(" or ")}` })),
});

function display(level: string): "on" | "off" {
	return level === "off" ? "off" : "on";
}

export default function (pi: ExtensionAPI) {
	pi.registerTool({
		name: "set_thinking",
		label: "Set Thinking",
		description: "Set reasoning effort to medium (on) or low (off). Omit level to read the current value.",
		promptSnippet: "set_thinking('on'|'off') — turn thinking mode on or off",
		promptGuidelines: [
			"Use set_thinking when the user asks to enable/disable thinking or asks what mode is active.",
			"Always change the thinking mode by calling this tool. Never claim to have changed it without calling it.",
		],
		parameters: Params,

		async execute(_toolCallId: string, params: Static<typeof Params>): Promise<AgentToolResult> {
			const current = display(pi.getThinkingLevel());

			if (!params.level) {
				return { content: [{ type: "text", text: `Thinking mode is ${current}.` }] };
			}

			const level = params.level.trim().toLowerCase();
			if (level !== "off" && level !== "on") {
				return {
					content: [{ type: "text", text: `Invalid level "${params.level}". Valid: off, on` }],
					isError: true,
				};
			}

			pi.setThinkingLevel(level === "on" ? ON_LEVEL : "off");
			return { content: [{ type: "text", text: `Thinking mode: ${current} → ${level}` }] };
		},
	});

	// Pi 0.85.1 can reuse the old reasoning value after a tool call. Read the
	// live level for each request so a toggle takes effect within the same turn.
	pi.on("before_provider_request", async (event: BeforeProviderRequestEvent) => {
		const payload = event.payload as Record<string, unknown>;
		const level = pi.getThinkingLevel();
		payload.reasoning_effort = level === "off" ? "low" : ON_LEVEL;

		if (process.env.PI_DEBUG_PAYLOAD === "1") {
			console.error("=== PROVIDER REQUEST ===");
			const { tools: _tools, ...logPayload } = payload;
			console.error(`thinking=${level} | ${JSON.stringify(logPayload)}`);
		}
		return payload;
	});

	// DEBUG: log thinking-related response stream events
	if (process.env.PI_DEBUG_PAYLOAD === "1") {
		pi.on("message_update", async (event: MessageUpdateEvent) => {
			const e = event.assistantMessageEvent;
			if (e.type === "thinking_start" || e.type === "thinking_end") {
				console.error(`=== RESPONSE ${e.type} ===`);
			}
		});
	}
}
