
import dotenv from "dotenv";
import path from "path";
import { fileURLToPath } from "url";
import fetch from "node-fetch";
import { initChatModel } from "langchain/chat_models/universal";
import {
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { tool } from "langchain";
import z from "zod";
import FirecrawlApp from "@mendable/firecrawl-js";


const __dirname = path.dirname(fileURLToPath(import.meta.url));
dotenv.config({ path: path.resolve(__dirname, ".env") });

//making firecrawl instance 
const firecrawl = new FirecrawlApp({
  apiKey: process.env.FIRECRAWL_API_KEY,
});


//model instance using initChatModel
const model = await initChatModel(
  "groq:llama-3.1-8b-instant",
  {
    apiKey: process.env.GROQ_API_KEY,
    temperature: 0.1,
    maxTokens: 1000,
  }
);

//weather tool 
//api used = openweathermap
const getWeatherTool = tool(
  async ({ city }) => {
    const apiKey = process.env.OPENWEATHER_API_KEY;
    if (!apiKey) throw new Error("OPENWEATHER_API_KEY is not set in .env");

    const url = `https://api.openweathermap.org/data/2.5/weather?q=${encodeURIComponent(city)}&appid=${apiKey}&units=metric`;
    const res = await fetch(url);
    const data = await res.json();

    if (!res.ok) {
      const msg = data?.message || data?.cod || "Unknown error";
      if (res.status === 404) {
        return `City "${city}" not found. Please try a different city name (e.g. London, New York).`;
      }
      throw new Error(`Weather API failed (${res.status}): ${msg}`);
    }

    return `
City: ${data.name}
Temperature: ${data.main.temp}°C
Condition: ${data.weather[0].description}
Humidity: ${data.main.humidity}%
    `;
  },
  {
    name: "get_weather",
    description: "Fetch real-time weather for a city",
    schema: z.object({
      city: z.string(),
    }),
  }
);

//scrape tool
const scrapeWebsiteTool = tool(
  async ({ url }) => {
    if (!process.env.FIRECRAWL_API_KEY) {
      throw new Error("FIRECRAWL_API_KEY is not set in .env");
    }

    try {
      const result = await firecrawl.scrapeUrl(url, {
        formats: ["markdown"],
      });

      if (!result?.success) {
        throw new Error(result?.error || "Website scraping failed");
      }

      const content = result.markdown || result.data?.markdown || result.content;
      return content?.slice(0, 3000) || "No content found";
    } catch (err) {
      throw new Error(`Scrape failed: ${err.message || err}`);
    }
  },
  {
    name: "scrape_website",
    description: "Scrape readable text from a website",
    schema: z.object({
      url: z.string().url(),
    }),
  }
);


//binidng tools with groq model

const tools = {
  get_weather: getWeatherTool,
  scrape_website: scrapeWebsiteTool,
};

const modelWithTools = model.bindTools([
  getWeatherTool,
  scrapeWebsiteTool,
]);


//messages 
let messages = [
  new SystemMessage(`
You are an intelligent assistant.

Rules you MUST follow:
1. Use tools ONLY when needed.
2. When a tool returns data, DO NOT call any more tools.
3. After receiving tool results, write a FINAL answer that addresses ALL parts of the user's request.
4. If the user asked to scrape a website, summarize the key content from the scrape in your answer.
5. If you have enough information, respond in plain text.
`),
  new HumanMessage(
    "scrape the website  https://quotes.toscrape.com/ ad then tell me weather of mohali"
  ),
];

let maxSteps = 5;

while (maxSteps-- > 0) {
  const response = await modelWithTools.invoke(messages);
  messages.push(response);

  // No tool calls = model has produced its final text answer
  if (!response.tool_calls || response.tool_calls.length === 0) {
    console.log("FINAL ANSWER:");
    console.log(response.content);
    break;
  }

  // Execute each tool the model requested, then add results as ToolMessages
  for (const call of response.tool_calls) {
    const selectedTool = tools[call.name];
    try {
      const toolResult = await selectedTool.invoke({ ...call.args });
      // Print scraped content to console so the user sees the raw scrape output
      if (call.name === "scrape_website" && toolResult) {
        console.log("\n--- SCRAPED CONTENT ---");
        console.log(typeof toolResult === "string" ? toolResult.slice(0, 2000) : toolResult);
        console.log("--- END SCRAPED ---\n");
      }
      messages.push(new ToolMessage({ tool_call_id: call.id, content: toolResult }));
    } catch (err) {
      messages.push(new ToolMessage({ tool_call_id: call.id, content: `Error: ${err.message}` }));
    }
  }
}

if (maxSteps <= 0) {
  console.log(" Agent stopped (too many steps)");
}

