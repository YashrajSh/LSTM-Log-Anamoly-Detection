import json
from typing import Any

from src.log_anomaly.config import Settings
from src.log_anomaly.rag import KnowledgeBase


class AgenticReasoner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.knowledge_base = KnowledgeBase(settings)

    def explain_anomaly(self, logs: list[str], anomaly_score: float, top_references: int = 4) -> dict[str, Any]:
        references = self.knowledge_base.search("\n".join(logs), top_k=top_references)
        prompt = self._build_prompt(logs, anomaly_score, references)

        try:
            if self.settings.llm_provider.lower() == "openai" and self.settings.openai_api_key:
                response = self._call_openai(prompt)
            elif self.settings.llm_provider.lower() == "ollama":
                response = self._call_ollama(prompt)
            else:
                response = self._fallback_reasoning(logs, anomaly_score, references)
        except Exception as exc:
            response = self._fallback_reasoning(logs, anomaly_score, references)
            response["summary"] += f" External LLM call failed and local fallback reasoning was used instead: {type(exc).__name__}."

        response["references"] = references
        return response

    def _build_prompt(self, logs: list[str], anomaly_score: float, references: list[str]) -> str:
        ref_block = "\n".join(f"- {ref}" for ref in references) if references else "No references available."
        return f"""
You are a Senior Site Reliability Engineer.
You will receive a sequence of system logs and an anomaly score from an LSTM-based detector.
Your task is to infer the most likely root cause, summarize the incident, and recommend an action.

Return valid JSON with exactly these keys:
- root_cause
- recommended_action
- summary

Anomaly score: {anomaly_score:.4f}

Logs:
{chr(10).join(logs)}

Retrieved references:
{ref_block}
""".strip()

    def _call_openai(self, prompt: str) -> dict[str, Any]:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key)
        response = client.responses.create(
            model=self.settings.openai_model,
            input=prompt,
            temperature=0.2,
        )
        text = response.output_text
        return self._safe_parse(text)

    def _call_ollama(self, prompt: str) -> dict[str, Any]:
        import httpx

        response = httpx.post(
            f"{self.settings.ollama_base_url}/api/generate",
            json={
                "model": self.settings.ollama_model,
                "prompt": prompt,
                "stream": False,
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        return self._safe_parse(payload.get("response", ""))

    def _safe_parse(self, text: str) -> dict[str, Any]:
        try:
            parsed = json.loads(text)
            return {
                "root_cause": parsed.get("root_cause", "Unknown"),
                "recommended_action": parsed.get("recommended_action", "Investigate manually"),
                "summary": parsed.get("summary", text),
            }
        except json.JSONDecodeError:
            return {
                "root_cause": "Model returned unstructured output",
                "recommended_action": "Review the logs and refine the agent prompt/provider configuration",
                "summary": text.strip(),
            }

    def _fallback_reasoning(self, logs: list[str], anomaly_score: float, references: list[str]) -> dict[str, Any]:
        joined = " ".join(logs).lower()
        if "auth" in joined or "login" in joined or "password" in joined:
            root_cause = "Repeated authentication failure pattern"
            action = "Inspect source IPs, review access controls, and consider rate-limiting or temporary blocking."
        elif "disk" in joined or "storage" in joined or "i/o" in joined:
            root_cause = "Potential storage subsystem issue"
            action = "Check disk utilization, filesystem health, and recent storage-related alerts."
        elif "timeout" in joined or "unreachable" in joined or "connection" in joined:
            root_cause = "Likely network or dependency connectivity problem"
            action = "Inspect downstream service health, retry metrics, and network reachability."
        else:
            root_cause = "Sequence deviates from learned normal behavior"
            action = "Review the highest-scoring windows and correlate with infrastructure events."

        summary = (
            f"The detector flagged this sequence with anomaly score {anomaly_score:.4f}. "
            f"The fallback agent inferred: {root_cause}. "
            f"{'Knowledge references were consulted.' if references else 'No knowledge-base references were available.'}"
        )
        return {
            "root_cause": root_cause,
            "recommended_action": action,
            "summary": summary,
        }
