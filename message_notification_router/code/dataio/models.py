from pydantic import BaseModel, ConfigDict
import pandas as pd
from typing import Dict, Any

class DataBundle(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    messages: pd.DataFrame
    sample_messages: pd.DataFrame
    users: pd.DataFrame
    groups: pd.DataFrame
    group_members: pd.DataFrame
    business_accounts: pd.DataFrame
    user_business_history: pd.DataFrame
    message_history: pd.DataFrame
    message_events: pd.DataFrame
    images: pd.DataFrame
    voice_notes: pd.DataFrame
    daily_notification_summary: pd.DataFrame

    def model_dump(self, **kwargs) -> Dict[str, Any]:
        return {
            "messages": self.messages.to_dict(orient="records"),
            "sample_messages": self.sample_messages.to_dict(orient="records"),
            "users": self.users.to_dict(orient="records"),
            "groups": self.groups.to_dict(orient="records"),
            "group_members": self.group_members.to_dict(orient="records"),
            "business_accounts": self.business_accounts.to_dict(orient="records"),
            "user_business_history": self.user_business_history.to_dict(orient="records"),
            "message_history": self.message_history.to_dict(orient="records"),
            "message_events": self.message_events.to_dict(orient="records"),
            "images": self.images.to_dict(orient="records"),
            "voice_notes": self.voice_notes.to_dict(orient="records"),
            "daily_notification_summary": self.daily_notification_summary.to_dict(orient="records"),
        }
