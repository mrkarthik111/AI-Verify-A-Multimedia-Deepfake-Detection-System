# Run the AI Verify backend from a Mac

This setup runs the existing FastAPI backend on your Mac and exposes it through a temporary Cloudflare Quick Tunnel. It does **not** edit detector/model code, frontend files, or the existing Render deployment.

## Requirements

- macOS with an internet connection
- A Mac that remains awake and online while people use the website
- Enough free disk space and RAM for the models/dependencies
- Homebrew (https://brew.sh)

## 1. One-time setup

From the repository root:

```bash
chmod +x mac-local-backend/*.sh
./mac-local-backend/setup-mac.sh
```

This installs Python 3.11, FFmpeg, cloudflared, creates a local `.venv`, and installs the existing `backend/requirements.txt`.

## 2. Start the API

Open Terminal window 1:

```bash
./mac-local-backend/start-backend.sh
```

Check on the Mac at http://localhost:3000/health. Keep this terminal open.

## 3. Start the tunnel

Open Terminal window 2:

```bash
./mac-local-backend/start-tunnel.sh
```

Copy the HTTPS `https://....trycloudflare.com` address printed by cloudflared. Keep this terminal open too.

## 4. Connect the public website

The current deployed frontend reads its backend address from the root `config.js`, which currently points to Render. A Quick Tunnel URL is temporary and changes when restarted. To route the public website to the Mac, its frontend API base URL must be updated to the current tunnel URL and the frontend redeployed. **Do not replace the Render URL until the Mac API has passed tests.** Keep the Render URL saved as rollback.

A temporary Quick Tunnel is suitable for testing, not dependable production hosting. Anyone who has the tunnel URL can reach the exposed API. Do not upload confidential media while using an unprotected public tunnel. The Mac must stay powered on, awake, and online; when it sleeps or the tunnel stops, the backend is unavailable.

## 5. Stop

Press Ctrl+C in both terminal windows. The public tunnel URL stops working.

## Troubleshooting

- If setup fails during PyTorch installation, share the exact terminal error and whether the Mac is Apple silicon (M1/M2/M3/M4) or Intel. Do not change model code or install random package versions.
- If `/health` does not respond, confirm the backend terminal is still running.
- If the tunnel URL opens but API calls fail, verify the frontend is using that exact URL and that the backend is still running.

## Files intentionally left unchanged

- `backend/app.py`
- `backend/core.py`
- `backend/pretrained_detector.py`
- `backend/requirements.txt`
- `config.js`
- The existing Render service and Vercel deployment
