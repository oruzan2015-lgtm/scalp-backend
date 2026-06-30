from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr
from jose import jwt, JWTError
from datetime import datetime, timedelta
import os
import bcrypt

from database import get_supabase

router = APIRouter()

SECRET_KEY = os.getenv('JWT_SECRET', 'change-this-in-production')
ALGORITHM = 'HS256'
TOKEN_EXPIRE_DAYS = 30


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str
    language: str = 'he'


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


def create_token(user_id: str) -> str:
    expire = datetime.utcnow() + timedelta(days=TOKEN_EXPIRE_DAYS)
    return jwt.encode({'sub': user_id, 'exp': expire}, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail='טוקן לא תקין')


@router.post('/auth/register')
async def register(req: RegisterRequest):
    db = get_supabase()
    existing = db.table('users').select('id').eq('email', req.email).execute()
    if existing.data:
        raise HTTPException(status_code=409, detail='כתובת האימייל כבר רשומה')

    hashed = bcrypt.hashpw(req.password.encode(), bcrypt.gensalt()).decode()
    result = db.table('users').insert({
        'email': req.email,
        'password_hash': hashed,
        'language': req.language
    }).execute()

    user_id = result.data[0]['id']
    token = create_token(user_id)
    return {'token': token, 'user_id': user_id}


@router.post('/auth/login')
async def login(req: LoginRequest):
    db = get_supabase()
    result = db.table('users').select('id, password_hash').eq('email', req.email).execute()
    if not result.data:
        raise HTTPException(status_code=401, detail='אימייל או סיסמה שגויים')

    user = result.data[0]
    if not bcrypt.checkpw(req.password.encode(), user['password_hash'].encode()):
        raise HTTPException(status_code=401, detail='אימייל או סיסמה שגויים')

    token = create_token(user['id'])
    return {'token': token, 'user_id': user['id']}
