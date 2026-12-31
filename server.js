import "dotenv/config";
import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));
app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "index.html"));
});

if (!process.env.GEMINI_API_KEY) {
  console.error("Missing GEMINI_API_KEY in .env");
  process.exit(1);
}

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

// Simple Memory equivalent: Map<sessionId, Content[]>
const memory = new Map();
const MAX_HISTORY = 24;

// Add any API hostnames your workflow's http_request node needs
const ALLOWED_HOSTS = new Set([
  "api.open-meteo.com",
  "jsonplaceholder.typicode.com"
]);

const tools = [
  {
    functionDeclarations: [
      {
        name: "calculate",
        description: "Evaluate a math expression using +, -, *, /, %, and parentheses.",
        parameters: {
          type: "OBJECT",
          properties: {
            expression: { type: "STRING", description: "e.g. (25 * 4) + 10" }
          },
          required: ["expression"]
        }
      },
      {
        name: "http_request",
        description: "Fetch JSON or text from an allowlisted HTTPS URL.",
        parameters: {
          type: "OBJECT",
          properties: {
            url: { type: "STRING", description: "Full HTTPS URL" }
          },
          required: ["url"]
        }
      }
    ]
  }
];

function runCalculator(expression) {
  const cleaned = String(expression || "").replace(/\s+/g, "");
  if (!/^[0-9+\-*/().%]+$/.test(cleaned)) {
    return { error: "Invalid characters in expression." };
  }
  try {
    const result = Function(`"use strict"; return (${cleaned});`)();
    if (typeof result !== "number" || !Number.isFinite(result)) {
      return { error: "Expression did not evaluate to a finite number." };
    }
    return { expression: cleaned, result };
  } catch (err) {
    return { error: err.message || "Calculation failed." };
  }
}

async function runHttpRequest(urlString) {
  let parsed;
  try {
    parsed = new URL(urlString);
  } catch {
    return { error: "Invalid URL." };
  }
  if (parsed.protocol !== "https:") {
    return { error: "Only HTTPS URLs are allowed." };
  }
  if (!ALLOWED_HOSTS.has(parsed.hostname)) {
    return { error: `Host not allowed: ${parsed.hostname}` };
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 10000);
  try {
    const res = await fetch(parsed.toString(), { signal: controller.signal });
    const body = await res.text();
    return { status: res.status, ok: res.ok, body: body.slice(0, 6000) };
  } catch (err) {
    return { error: err.message || "HTTP request failed." };
  } finally {
    clearTimeout(timer);
  }
}

app.post("/api/chat", async (req, res) => {
  try {
    const sessionId = String(req.body?.sessionId || "default");
    const message = String(req.body?.message || "").trim();
    if (!message) {
      return res.status(400).json({ error: "message is required" });
    }

    const prior = memory.get(sessionId) ?? [];
    const contents = [...prior, { role: "user", parts: [{ text: message }] }];

    let reply = "";
    const toolTrace = [];

    for (let i = 0; i < 6; i++) {
      const response = await ai.models.generateContent({
        model: "gemini-2.5-flash",
        contents,
        config: {
          systemInstruction:
            "You are First AI Agent. Use calculate for math and http_request for approved API lookups.",
          tools
        }
      });

      const calls = response.functionCalls ?? [];
      if (calls.length === 0) {
        reply = response.text ?? "";
        break;
      }

      contents.push({
        role: "model",
        parts: calls.map((call) => ({ functionCall: call }))
      });

      const responses = [];
      for (const call of calls) {
        let output;
        if (call.name === "calculate") {
          output = runCalculator(call.args?.expression);
        } else if (call.name === "http_request") {
          output = await runHttpRequest(call.args?.url);
        } else {
          output = { error: `Unknown tool: ${call.name}` };
        }
        toolTrace.push({ tool: call.name, args: call.args, output });
        responses.push({ functionResponse: { name: call.name, response: output } });
      }

      contents.push({ role: "user", parts: responses });
    }

    const updated = [
      ...prior,
      { role: "user", parts: [{ text: message }] },
      { role: "model", parts: [{ text: reply }] }
    ].slice(-MAX_HISTORY);

    memory.set(sessionId, updated);
    return res.json({ sessionId, reply, toolTrace });
  } catch (err) {
    console.error(err);
    return res.status(500).json({ error: err?.message || "Server error" });
  }
});

const PORT = Number(process.env.PORT || 3000);
app.listen(PORT, () => {
  console.log(`Server running at http://localhost:${PORT}`);
});