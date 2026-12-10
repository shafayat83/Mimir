"""
Quick launch script for Mimir FastAPI server.
"""

import uvicorn

if __name__ == "__main__":
    print("🚀 Starting Mimir AI Server on http://0.0.0.0:8000...")
    uvicorn.run("mimir.api.server:app", host="0.0.0.0", port=8000, reload=False)

