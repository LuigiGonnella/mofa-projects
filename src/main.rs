//! Minimal mofa-kernel + LLM usage example.
//!
//! Shows how to:
//! 1. Define a custom Agent by implementing `MoFAAgent`.
//! 2. Inject an `LLMClient` backed by OpenAI (or any compatible endpoint).
//! 3. Drive the agent through its lifecycle and get a real LLM response.
//!
//! Required env vars:
//!   OPENAI_API_KEY  — your API key
//!   OPENAI_BASE_URL — optional, override endpoint (e.g. Ollama at http://localhost:11434/v1)
//!   OPENAI_MODEL    — optional, model name (defaults to gpt-4o)

use std::sync::Arc;

use dotenvy::dotenv;
use mofa_sdk::kernel::agent::prelude::*;
// prelude contains, from kernel, {
//         AgentCapabilities, AgentCapabilitiesBuilder, AgentContext, AgentError, AgentInput,
//         AgentMetadata, AgentOutput, AgentResult, AgentState, MoFAAgent,
//     };
use mofa_sdk::llm::{LLMClient, openai_from_env};

// ── 1. Define the Agent ──────────────────────────────────────────────────────

struct LLMAgent {
    id: String,
    name: String,
    capabilities: AgentCapabilities,
    state: AgentState,
    /// The injected LLM client — no LLM logic lives in the kernel layer.
    client: LLMClient,
}

impl LLMAgent {
    fn new(client: LLMClient) -> Self {
        let capabilities = AgentCapabilities::builder()
            .tag("llm")
            .tag("qa")
            .input_type(InputType::Text)
            .output_type(OutputType::Text)
            .supports_streaming(false)
            .build();

        Self {
            id: "llm-agent-1".to_string(),
            name: "LLM Agent".to_string(),
            capabilities,
            state: AgentState::Created,
            client,
        }
    }
}

// ── 2. Implement MoFAAgent ────────────────────────────────────────────────────

#[async_trait]
impl MoFAAgent for LLMAgent {
    fn id(&self) -> &str { &self.id }
    fn name(&self) -> &str { &self.name }
    fn capabilities(&self) -> &AgentCapabilities { &self.capabilities }
    fn state(&self) -> AgentState { self.state.clone() }

    async fn initialize(&mut self, _ctx: &AgentContext) -> AgentResult<()> {
        println!("[{}] ready.", self.name);
        self.state = AgentState::Ready;
        Ok(())
    }

    async fn execute(
        &mut self,
        input: AgentInput,
        _ctx: &AgentContext,
    ) -> AgentResult<AgentOutput> {
        self.state = AgentState::Executing;
        let question = input.to_text();
        println!("[{}] question: {question}", self.name);

        // Call the LLM — ask_with_system is the simplest one-shot helper.
        let answer = self
            .client
            .ask_with_system(
                "You are a concise Rust expert. Answer clearly and briefly.",
                &question,
            )
            .await
            .map_err(|e| AgentError::ExecutionFailed(e.to_string()))?;

        println!("[{}] answer received ({} chars)", self.name, answer.len());
        self.state = AgentState::Ready;
        Ok(AgentOutput::text(answer))
    }

    async fn shutdown(&mut self) -> AgentResult<()> {
        self.state = AgentState::Shutdown;
        Ok(())
    }
}

// ── 3. Run the agent ─────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load .env file if present (silently ignored if missing).
    dotenv().ok();

    // Build provider from env — reads OPENAI_API_KEY (+ optional BASE_URL / MODEL).
    let provider = openai_from_env()?;
    let client = LLMClient::new(Arc::new(provider));

    let mut agent = LLMAgent::new(client);
    let ctx = AgentContext::new("exec-001");

    // Lifecycle: Created → Ready
    agent.initialize(&ctx).await?;

    // Single question → LLM answer
    let input = AgentInput::text("What is the 'dyn' keyword in Rust? Explain in 2 sentences.");
    let output = agent.execute(input, &ctx).await?;

    println!("\n=== Answer ===\n{}", output.as_text().unwrap_or("(empty)"));

    agent.shutdown().await?;
    Ok(())
}

