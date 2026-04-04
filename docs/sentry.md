# sentry setup

1. create a sentry project for edgechef (https://sentry.io)
2. add DSN to `.env` (never commit secrets)
3. integrate sentry-sdk in all python entrypoints
4. verify error reporting in dev and prod

see sentry docs for python/flask/fastapi integration details.
