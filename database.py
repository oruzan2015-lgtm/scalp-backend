from supabase import create_client, Client
from functools import lru_cache
import os

@lru_cache(maxsize=1)
def get_supabase() -> Client:
    url = os.environ['SUPABASE_URL']
    key = os.environ['SUPABASE_SERVICE_KEY']
    return create_client(url, key)


async def save_diagnosis(
    image_url: str,
    result: dict,
    user_id: str | None = None,
    corrected_class: str | None = None
) -> dict:
    db = get_supabase()
    row = {
        'image_url': image_url,
        'primary_class': result['detections'][0]['class'],
        'confidence': result['detections'][0]['confidence'],
        'status': result['status'],
        'full_result': result,
        'corrected_class': corrected_class,
        'user_id': user_id,
    }
    resp = db.table('diagnoses').insert(row).execute()
    return resp.data[0]


async def get_diagnoses(limit: int = 50, offset: int = 0) -> list:
    db = get_supabase()
    resp = (
        db.table('diagnoses')
        .select('id, image_url, primary_class, confidence, status, corrected_class, created_at')
        .order('created_at', desc=True)
        .range(offset, offset + limit - 1)
        .execute()
    )
    return resp.data


async def update_diagnosis_correction(diagnosis_id: str, corrected_class: str) -> dict:
    db = get_supabase()
    resp = (
        db.table('diagnoses')
        .update({'corrected_class': corrected_class, 'is_reviewed': True})
        .eq('id', diagnosis_id)
        .execute()
    )
    return resp.data[0]


async def check_subscription(user_id: str) -> bool:
    db = get_supabase()
    resp = (
        db.table('subscriptions')
        .select('id, status, expires_at')
        .eq('user_id', user_id)
        .eq('status', 'active')
        .gte('expires_at', 'now()')
        .execute()
    )
    return len(resp.data) > 0


async def upload_image(image_bytes: bytes, filename: str) -> str:
    db = get_supabase()
    path = f'diagnoses/{filename}'
    db.storage.from_('images').upload(
        path,
        image_bytes,
        file_options={'content-type': 'image/jpeg'}
    )
    url = db.storage.from_('images').get_public_url(path)
    return url
