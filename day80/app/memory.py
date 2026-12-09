
class ConversationMemory:

    def __init__(self, max_messages=10):

        self.sessions = {}
        self.max_messages = max_messages

    def add_message(self, session_id, role, content):

        if session_id not in self.sessions:
            self.sessions[session_id] = []

        self.sessions[session_id].append({
            "role": role,
            "content": content
        })

        self.sessions[session_id] = (
            self.sessions[session_id][-self.max_messages:]
        )

    def get_history(self, session_id):

        return self.sessions.get(session_id, [])

    def clear(self, session_id):

        self.sessions.pop(session_id, None)

    def build_context(self, session_id):

        history = self.get_history(session_id)

        if not history:
            return ""

        context = "\n".join(
            f"{item['role']}: {item['content']}"
            for item in history
        )

        return context
