"""공개 데모(Vercel) 진입점. 서버에 방문자 기록을 저장하지 않는다."""

from backend.config import BackendSettings
from backend.main import create_app

app = create_app(BackendSettings(database_url="sqlite:///:memory:", demo_mode=True))
