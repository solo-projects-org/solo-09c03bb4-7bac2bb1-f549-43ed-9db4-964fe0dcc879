# Cross-card synchronous BatchNorm coordinator.
#
# Zero runtime dependencies: only Node's standard library is used, so the
# image contains the service and nothing else.  The heap is capped to keep the
# resident footprint comfortably under the 64 MiB budget.
FROM node:22-bookworm-slim

ENV NODE_ENV=production \
    PORT=8080 \
    HOST=0.0.0.0 \
    DIM=64 \
    EPS=1 \
    ALPHA=0.5 \
    MAX_PENDING_VALUES=400000 \
    NODE_OPTIONS="--max-old-space-size=48 --max-semi-space-size=1"

WORKDIR /app

COPY app ./app
COPY package.json ./

# Run unprivileged.
USER node

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=3s --retries=3 \
  CMD node -e "require('http').get('http://127.0.0.1:'+(process.env.PORT||8080)+'/healthz',r=>process.exit(r.statusCode===200?0:1)).on('error',()=>process.exit(1))"

CMD ["node", "app/server.js"]
