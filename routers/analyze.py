from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import uuid
import os

from inference import get_detector
from database import save_diagnosis, upload_image, check_subscription
from routers.auth import verify_token

router = APIRouter()
security = HTTPBearer(auto_error=False)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_TYPES = {'image/jpeg', 'image/png', 'image/webp', 'image/heic'}


@router.post('/analyze')
async def analyze_image(
    file: UploadFile = File(...),
    credentials: HTTPAuthorizationCredentials | None = Depends(security)
):
    # בדיקת גודל וסוג קובץ
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail='סוג קובץ לא נתמך. השתמש ב-JPEG, PNG, או WebP')

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail='הקובץ גדול מדי. מקסימום 10MB')

    # זיהוי משתמש (אופציונלי)
    user_id = None
    if credentials:
        try:
            payload = verify_token(credentials.credentials)
            user_id = payload.get('sub')
            # בדיקת מנוי פעיל
            has_subscription = await check_subscription(user_id)
            if not has_subscription:
                raise HTTPException(status_code=403, detail='נדרש מנוי פעיל לשימוש בשירות')
        except HTTPException:
            raise
        except Exception:
            pass

    # הרצת המודל
    try:
        detector = get_detector(os.getenv('MODEL_PATH', 'best.onnx'))
        result = detector.predict(image_bytes)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail='המודל עדיין לא מוכן, נסה שוב בקרוב')
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'שגיאה בניתוח התמונה: {str(e)}')

    # שמירה אנונימית ב-DB
    try:
        filename = f'{uuid.uuid4()}.jpg'
        image_url = await upload_image(image_bytes, filename)
        await save_diagnosis(image_url, result, user_id)
    except Exception:
        pass  # שגיאת שמירה לא תעצור את התשובה

    return {
        'success': True,
        'disclaimer': 'זהו כלי בירור ראשוני בלבד - אינו מחליף אבחון רפואי מקצועי',
        **result
    }
