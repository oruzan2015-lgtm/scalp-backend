from fastapi import APIRouter, HTTPException, Depends, Header
from pydantic import BaseModel
import os

from database import get_diagnoses, update_diagnosis_correction

router = APIRouter()

ADMIN_KEY = os.getenv('ADMIN_SECRET_KEY', 'change-this-admin-key')


def verify_admin(x_admin_key: str = Header(...)):
    if x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail='גישה נדחית')


class CorrectionRequest(BaseModel):
    corrected_class: str


@router.get('/admin/diagnoses')
async def list_diagnoses(
    limit: int = 50,
    offset: int = 0,
    _=Depends(verify_admin)
):
    diagnoses = await get_diagnoses(limit=limit, offset=offset)
    return {'diagnoses': diagnoses, 'count': len(diagnoses)}


@router.patch('/admin/diagnoses/{diagnosis_id}')
async def correct_diagnosis(
    diagnosis_id: str,
    req: CorrectionRequest,
    _=Depends(verify_admin)
):
    updated = await update_diagnosis_correction(diagnosis_id, req.corrected_class)
    return {'success': True, 'updated': updated}
