# Repolytix on Windows

Install Python 3.11 or newer, Node.js with npm, and Git. From the repository root in PowerShell, run this once for your Windows account.

```powershell
.\install-windows.ps1 -StartAtLogin
```

The installer creates a project-local Python environment, builds the frontend, and adds a Repolytix shortcut to the Start menu. The optional `-StartAtLogin` flag also adds a shortcut to the current user's Startup folder. The sign-in shortcut runs without opening a browser.

Open **Repolytix** from Start for the first launch. The shortcut starts the local service if needed and opens [localhost](http://localhost:5173/) when it is ready. The compiled UI and FastAPI share port 5173 on loopback. No separate Vite or port 8000 server is required. The launcher retries unexpected exits with increasing delays and stops after repeated startup failures. Diagnostics are in `data/local-server.log`.

Keep the checkout in place. Re-run the installer after moving it or pulling frontend or dependency changes. If moving the checkout, remove the old shortcuts first and recreate the virtual environment. Sign out and back in to pick up backend changes. To disable sign-in startup, remove Repolytix from the Startup folder (Win+R, `shell:startup`). The Start menu shortcut continues to work.

The local server and Vite development server use the same default port. For development, use a different Vite port and run the development API on port 8000. This setup does not change hosted deployments.
