"""Run the real ASGI application behind a synchronous runner HTTP transport."""

import asyncio

import httpx


class ASGISyncTransport(httpx.BaseTransport):
    def __init__(self, app, loop=None):
        self.app = app
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                pass
        self.loop = loop

    def handle_request(self, request):
        async def call():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app), base_url=str(request.url)
            ) as client:
                response = await client.request(
                    request.method,
                    str(request.url),
                    headers=request.headers,
                    content=request.content,
                )
                return httpx.Response(
                    response.status_code,
                    headers=response.headers,
                    content=response.content,
                    request=request,
                )

        if self.loop is not None and self.loop.is_running():
            return asyncio.run_coroutine_threadsafe(call(), self.loop).result()
        return asyncio.run(call())
