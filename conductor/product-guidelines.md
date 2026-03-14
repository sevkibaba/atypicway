# Product Guidelines: AI Music Creation Studio (AtypicWay)

## 1. Prose & Documentation Style
- **Technical & Concise:** All documentation, guides, and internal code comments should prioritize technical accuracy and brevity. Avoid unnecessary conversational filler.
- **Structured Content:** Use clear headings, subheadings, and bolding for key terms to ensure information is easy to scan.
- **Workflow-Oriented:** Documentation should focus on practical steps and reproducible workflows for AI-assisted music creation.

## 2. Branding & Tone
- **Minimalist & Functional:** The project's tone is simple and direct. Avoid marketing-heavy language or "fluff." Focus on the functional capabilities of the tool.
- **CLI Identity:** The CLI should feel like a professional tool, providing high-signal feedback and clear instructions.

## 3. CLI UX Principles
- **Performance-First:** Prioritize low latency and high execution speed for all operations, especially those involving AI model inference and audio processing.
- **Discoverability:** Ensure commands and flags are easy to find using a consistent help structure. Use descriptive but concise command names.
- **Help Documentation:** Every command should include a `-h` or `--help` flag with clear, concise descriptions of its purpose and arguments.

## 4. Error Handling & Communication
- **Detailed & Technical:** When an error occurs, provide full technical details, including stack traces and log outputs, to facilitate rapid debugging.
- **Contextual Logs:** Error messages should include relevant project context (e.g., the specific AI model being used or the file path causing the issue).
- **Graceful Failure:** The CLI should handle errors without crashing, providing as much information as possible before exiting.

## 5. Coding Standards (Prose)
- **Documented API:** Any internal APIs or shared modules should be documented with concise docstrings.
- **Clear Variable Naming:** Use descriptive names for variables and functions to maintain clarity without requiring excessive comments.
