# MediChat AI

A Streamlit health companion by Ahkeeshan Sarvananthan. Keep visit notes, discuss general health questions, organise appointments and records, and share selected information with people you trust.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
streamlit run app.py
```

Without credentials the app is a temporary guest journal. Refreshing ends a session. Guest data is cleared on sign-in. Export before leaving.

### Optional configuration

Place secrets in the ignored file `.streamlit/secrets.toml` or the deployment's secret manager. Never commit credentials. Provider keys are independent. Configure only providers you trust to process the supplied information.

```toml
OPENAI_API_KEY = ""
ANTHROPIC_API_KEY = ""
GROQ_API_KEY = ""
OPENAI_MODEL = "gpt-6.1-terra-healthcare"
OPENAI_VISION_MODEL = "gpt-6.1-terra-healthcare"
SEARCH_MODEL = "gpt-6.1-terra"
ENABLE_DUAL_REVIEW = true
ENABLE_RAG = false
ADMIN_PASSWORD = ""
PROFILE_SALT = ""
# [firebase]
# Add the fields from a private Firebase service account here.
```

- Chat, PDF explanations, image discussion, prescription transcription and visit summaries use OpenAI, Anthropic or Groq in that order. The OpenAI Responses API requests `store=False` and falls back to GPT-6.1 Terra on model access errors. Provider retention policies still apply. Voice transcription uses Groq or OpenAI. With AI review on, Claude reviews the OpenAI chat draft along with the question, context and attachments. A complete correction replaces the draft. An escalation also displays the emergency warning. Groq can review if configured and Claude is unavailable. Incomplete reviews are labelled. If OpenAI supplied the original answer and no other provider returns a review, a separate OpenAI model (OPENAI_REVIEW_MODEL, default gpt-6.2-sol-healthcare) can review it. This is labelled in chat. Set ENABLE_DUAL_REVIEW to false to disable both.
- In Health library, an explicit topic search uses OpenAI web search limited to public health domains. History, uploaded documents and profile data are excluded from library requests. Static links work offline from the AI service.
- To enable legacy semantic search, install `requirements-search.txt`, set `ENABLE_RAG=true` and opt in within chat. Initial use downloads MiniLM and builds a FAISS index from available PubMedQA and MedDialog rows. This optional corpus includes dialogue examples and is not a guideline database. No substitute citations are generated if retrieval fails.
- Firebase enables persistent profiles. Both `[firebase]` and `[firebase_service_account]` are accepted. Keep the existing private PROFILE_SALT unchanged. If absent, the app creates a random installation salt in medichat_config/identity on first account use and checks for legacy IDs. Old PIN hashes upgrade after successful login. Require server-only Firestore access and deny direct client access. Use a separate project for testing.
- Existing conversation and profile data are read in place. New uploads use separate records documents. Full files are retained up to 600 KB. Larger files up to 8 MB store notes and extracted text only. For non-Latin scripts use the UTF-8 text export. PDF fonts have limited character coverage.
- Import an ICS file or an approved calendar feed. You can save a private feed link and enable refresh on opening Appointments after an hour. Disconnect to remove the saved link. Imported appointments remain. To allow a specific additional calendar host, set CALENDAR_HOSTS to a comma-separated list of trusted hostnames. Recurring series import the first instance only.
- Mobile navigation uses Home, Chats, Check, Records and More. Choose AI language and edit remembered facts in Profile & settings. Auto memory starts on. A local English pattern matcher saves selected first-person reports of conditions, symptoms, medicines, allergies and visits. It can make mistakes. Review saved items under each answer or pause and forget them in settings. Later AI chats include these unverified reports while enabled. Deleting a conversation and removing remembered items are separate actions. Broader personalisation and AI review start off. Personalisation can include saved profile data, recent report summaries and relevant past questions even when automatic memory is paused. Past questions are matched locally using keywords or MiniLM when enabled. New Care Circle connections grant no categories by default.
- Chat and Symptom check show rule-based urgency estimates when applicable. Level 1 is most urgent and bypasses chat generation when detected locally. This scale is not a validated clinical triage instrument. Visit planner combines selected reports, recent measurements and questions for an appointment in a PDF or text file.
- Evaluation shows session-level metrics. Setting ADMIN_PASSWORD with Firestore enables a protected service dashboard and storage of operational metadata for non-emergency messages. These metrics exclude message bodies, usernames and filenames. Configure access and retention before enabling.
- Account email addresses are identifiers, not verified identities. Confirm people independently before sharing. Review authentication, service permissions, provider agreements, privacy obligations, usage quotas and clinical safety before handling real patient data.

## Verification

```sh
python -m pip install pytest
python -m pytest -q
# For the additional integration test, run a local Firestore emulator on port 8964.
FIRESTORE_EMULATOR_HOST=127.0.0.1:8964 python -m pytest -q
```

Tests use synthetic data. The integration test uses a demo project and requires the localhost emulator. UI checks cover routing and guest history. Check mobile breakpoints and any configured external providers separately before release.

## Limits

This is an educational project. It cannot diagnose, prescribe, interpret scans definitively or rule out emergencies. Emergency alerts use limited English text patterns and can miss symptoms or over-trigger. Verify all reports and medication information with a qualified professional. For an emergency call 000 in Australia or your local emergency number.

Manrope and Source Sans 3 are distributed with their licenses under assets/fonts.

© 2026 Ahkeeshan Sarvananthan.
