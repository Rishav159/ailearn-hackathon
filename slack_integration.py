"""Slack integration module for reading messages and sending DMs."""
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime
import os


@dataclass
class SlackMessage:
    """Represents a Slack message."""
    channel_id: str
    channel_name: str
    user_id: str
    username: str
    text: str
    timestamp: str
    message_ts: str


@dataclass
class SlackChannel:
    """Represents a Slack channel."""
    channel_id: str
    channel_name: str
    is_private: bool


class SlackIntegration:
    """Manages Slack workspace integration."""
    
    def __init__(self, bot_token: Optional[str] = None):
        """
        Initialize Slack integration.
        
        Args:
            bot_token: Slack bot token (OAuth token). If not provided, will try to get from SLACK_BOT_TOKEN env var.
        
        Raises:
            ValueError: If bot token is not provided and not found in environment variables.
        """
        self.bot_token = bot_token or os.getenv("SLACK_BOT_TOKEN")
        if not self.bot_token:
            raise ValueError(
                "Slack bot token is required. Provide it as argument or set SLACK_BOT_TOKEN environment variable."
            )
        self.client = WebClient(token=self.bot_token)
    
    def get_all_public_channels(self) -> List[SlackChannel]:
        """
        Get all public channels in the workspace.
        
        Returns:
            List of SlackChannel objects representing public channels
        
        Raises:
            SlackApiError: If the API call fails
        """
        try:
            response = self.client.conversations_list(
                types="public_channel",
                exclude_archived=True
            )
            
            channels = []
            for channel in response["channels"]:
                channels.append(SlackChannel(
                    channel_id=channel["id"],
                    channel_name=channel["name"],
                    is_private=False
                ))
            
            return channels
        except SlackApiError as e:
            raise SlackApiError(f"Failed to fetch public channels: {e.response['error']}")
    
    def get_channel_messages(
        self,
        channel_id: str,
        limit: int = 100,
        oldest: Optional[str] = None,
        latest: Optional[str] = None
    ) -> List[SlackMessage]:
        """
        Get messages from a specific channel.
        
        Args:
            channel_id: The channel ID to read messages from
            limit: Maximum number of messages to retrieve (default: 100, max: 1000)
            oldest: Unix timestamp of the oldest message to retrieve (optional)
            latest: Unix timestamp of the newest message to retrieve (optional)
        
        Returns:
            List of SlackMessage objects
        
        Raises:
            SlackApiError: If the API call fails
        """
        try:
            # Join the channel if not already a member
            try:
                self.client.conversations_join(channel=channel_id)
            except SlackApiError as e:
                # If already a member or other error, continue
                if e.response["error"] != "already_in_channel":
                    pass
            
            # Fetch messages
            params = {
                "channel": channel_id,
                "limit": min(limit, 1000)  # Slack API max is 1000
            }
            if oldest:
                params["oldest"] = oldest
            if latest:
                params["latest"] = latest
            
            response = self.client.conversations_history(**params)
            
            messages = []
            user_cache = {}  # Cache user info to avoid repeated API calls
            
            for message in response["messages"]:
                # Skip bot messages and messages without text
                if "bot_id" in message or "text" not in message:
                    continue
                
                user_id = message.get("user", "")
                if not user_id:
                    continue
                
                # Get username from cache or API
                if user_id not in user_cache:
                    try:
                        user_info = self.client.users_info(user=user_id)
                        user_cache[user_id] = user_info["user"].get("name", "unknown")
                    except SlackApiError:
                        user_cache[user_id] = "unknown"
                
                # Get channel name
                try:
                    channel_info = self.client.conversations_info(channel=channel_id)
                    channel_name = channel_info["channel"].get("name", "unknown")
                except SlackApiError:
                    channel_name = "unknown"
                
                messages.append(SlackMessage(
                    channel_id=channel_id,
                    channel_name=channel_name,
                    user_id=user_id,
                    username=user_cache[user_id],
                    text=message.get("text", ""),
                    timestamp=message.get("ts", ""),
                    message_ts=message.get("ts", "")
                ))
            
            return messages
        except SlackApiError as e:
            raise SlackApiError(f"Failed to fetch messages from channel {channel_id}: {e.response['error']}")
    
    def get_all_public_channel_messages(
        self,
        limit_per_channel: int = 100,
        oldest: Optional[str] = None,
        latest: Optional[str] = None
    ) -> List[SlackMessage]:
        """
        Get messages from ALL public channels in the workspace.
        
        Args:
            limit_per_channel: Maximum number of messages to retrieve per channel (default: 100)
            oldest: Unix timestamp of the oldest message to retrieve (optional)
            latest: Unix timestamp of the newest message to retrieve (optional)
        
        Returns:
            List of SlackMessage objects from all public channels
        
        Raises:
            SlackApiError: If the API call fails
        """
        all_messages = []
        public_channels = self.get_all_public_channels()
        
        for channel in public_channels:
            try:
                channel_messages = self.get_channel_messages(
                    channel_id=channel.channel_id,
                    limit=limit_per_channel,
                    oldest=oldest,
                    latest=latest
                )
                all_messages.extend(channel_messages)
            except SlackApiError as e:
                # Log error but continue with other channels
                print(f"Warning: Failed to fetch messages from channel {channel.channel_name}: {e}")
                continue
        
        return all_messages
    
    def send_dm(
        self,
        user_id: str,
        text: str,
        thread_ts: Optional[str] = None
    ) -> Dict:
        """
        Send a direct message to a user in the workspace.
        
        Args:
            user_id: The Slack user ID to send the message to
            text: The message text to send
            thread_ts: Optional timestamp of a thread to reply to
        
        Returns:
            Dictionary containing the API response with message details
        
        Raises:
            SlackApiError: If the API call fails
        """
        try:
            # Open a DM conversation with the user
            response = self.client.conversations_open(users=[user_id])
            channel_id = response["channel"]["id"]
            
            # Send the message
            params = {
                "channel": channel_id,
                "text": text
            }
            if thread_ts:
                params["thread_ts"] = thread_ts
            
            result = self.client.chat_postMessage(**params)
            return {
                "ok": result["ok"],
                "channel": result["channel"],
                "ts": result["ts"],
                "message": result["message"]
            }
        except SlackApiError as e:
            raise SlackApiError(f"Failed to send DM to user {user_id}: {e.response['error']}")
    
    def get_user_id_by_email(self, email: str) -> Optional[str]:
        """
        Get a user's Slack ID by their email address.
        
        Args:
            email: The user's email address
        
        Returns:
            User ID if found, None otherwise
        
        Raises:
            SlackApiError: If the API call fails
        """
        try:
            response = self.client.users_lookupByEmail(email=email)
            if response["ok"]:
                return response["user"]["id"]
            return None
        except SlackApiError as e:
            if e.response["error"] == "users_not_found":
                return None
            raise SlackApiError(f"Failed to lookup user by email: {e.response['error']}")
    
    def get_user_id_by_username(self, username: str) -> Optional[str]:
        """
        Get a user's Slack ID by their username.
        
        Args:
            username: The user's Slack username (without @)
        
        Returns:
            User ID if found, None otherwise
        
        Raises:
            SlackApiError: If the API call fails
        """
        try:
            response = self.client.users_list()
            if response["ok"]:
                for user in response["members"]:
                    if user.get("name") == username:
                        return user["id"]
            return None
        except SlackApiError as e:
            raise SlackApiError(f"Failed to lookup user by username: {e.response['error']}")

