import type { Config } from "@react-router/dev/config";

export default {
  // SPA mode: build static files that the FastAPI server serves directly (see server/main.py).
  ssr: false,
} satisfies Config;
