-- הרץ את זה ב-Supabase SQL Editor

-- טבלת משתמשים
create table users (
  id uuid primary key default gen_random_uuid(),
  email text unique not null,
  password_hash text not null,
  language text default 'he',
  created_at timestamptz default now()
);

-- טבלת מנויים
create table subscriptions (
  id uuid primary key default gen_random_uuid(),
  user_id uuid references users(id) on delete cascade,
  status text default 'active',
  plan text default 'monthly',
  expires_at timestamptz not null,
  created_at timestamptz default now()
);

-- טבלת אבחונים (אנונימי)
create table diagnoses (
  id uuid primary key default gen_random_uuid(),
  image_url text not null,
  primary_class text not null,
  confidence float not null,
  status text not null,
  full_result jsonb not null,
  corrected_class text,
  is_reviewed boolean default false,
  user_id uuid references users(id) on delete set null,
  created_at timestamptz default now()
);

-- Storage bucket לתמונות
insert into storage.buckets (id, name, public)
values ('images', 'images', true);

-- אינדקסים לביצועים
create index on diagnoses(created_at desc);
create index on diagnoses(is_reviewed);
create index on subscriptions(user_id, status, expires_at);
