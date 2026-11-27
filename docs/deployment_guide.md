# Deploy MedDriftGuard on Render or Railway

The repository provides a single Docker web service. Its container starts the
existing FastAPI process on loopback (`127.0.0.1:8000`) and then starts the
Streamlit UI on the host-provided `PORT`. The API is not exposed as a second
public service. No secrets or local `.env` files are needed for the current demo.

## Render

1. Push this repository to GitHub and connect it in Render.
2. Choose **Blueprint** and select the repository; Render reads `render.yaml`.
3. Review the service and plan before creating it. The checked-in blueprint
   selects Render's free web-service plan; free services can spin down while
   idle and may take time to wake.
4. Wait for the service health check, then open its generated `onrender.com`
   URL. `/` serves Streamlit; `/_stcore/health` can be used for a Streamlit
   health check if you change the Blueprint.

## Railway

1. Create a Railway project and add one service from this GitHub repository.
2. Leave the service root directory at the repository root. Railway detects the
   root `Dockerfile` and builds the combined API/UI container.
3. Add a public domain for the service in Railway's Networking settings and
   use that URL to open Streamlit.
4. If Railway does not provide `PORT` for the deployment, set it to `8501`.

## Retrieval and resource requirements

By default, the Docker image installs the UI extra without FastEmbed. The
retriever remains operational with its built-in deterministic vector fallback
alongside BM25. To enable FastEmbed embeddings, set the build variable
`MEDDRIFTGUARD_ENABLE_FASTEMBED=true` and rebuild. This installs the retrieval
extra; the embedding model is downloaded when the first chat request initializes
the API, so the selected host plan must have enough memory, disk, and outbound
network access. This setting does not download a trained MedDriftGuard model.

## Prototype limitations

- The service is a public demo with no user authentication. Do not enter
  identifying patient information or treat it as a clinical service.
- Conversation UI history and patient-state ledgers are held in memory. They are
  lost when the service restarts or sleeps; the design is intended for one
  instance, not horizontally scaled replicas.
- Chat generation and claim verification remain deterministic demo components.
  Hindi and Roman Hinglish input detection is supported, but answer text uses
  English source excerpts and is not translated.
- PDF/FAISS remains optional and is not enabled by this deployment image.

To run both services locally in one terminal using the same process supervisor:

```powershell
$env:PORT = "8501"
python deploy/run_services.py
```

For the regular two-terminal development workflow, see [demo_guide.md](./demo_guide.md).
