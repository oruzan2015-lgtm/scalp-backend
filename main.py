from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers.analyze import router as analyze_router
from routers.auth import router as auth_router
from routers.admin import router as admin_router

app = FastAPI(
    title='Scalp Detector API',
    version='1.0.0',
    docs_url='/docs'
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(analyze_router, tags=['Analysis'])
app.include_router(auth_router, tags=['Auth'])
app.include_router(admin_router, tags=['Admin'])


@app.get('/')
def root():
    return {'status': 'ok', 'service': 'Scalp Detector API v1.0'}


@app.get('/health')
def health():
    return {'status': 'healthy'}
