"""Bounded provider failure handling shared by live DeepSeek adapters."""
from threading import Lock
from time import monotonic


class DeepSeekRejected(RuntimeError):
    def __init__(self,status_code,reason,retry_after=None):
        self.status_code=status_code
        self.reason=reason
        self.retry_after=retry_after
        super().__init__(f'DeepSeek HTTP {status_code}: {reason}')


class DeepSeekTransport:
    endpoint='https://api.deepseek.com/chat/completions'
    _account_failures={401:'authentication_failed',402:'insufficient_balance',403:'access_denied',429:'rate_limited'}

    def __init__(self,client):
        self.client=client
        self.lock=Lock()
        self.blocked_until=0.0
        self.blocked_status=None

    def post(self,payload):
        with self.lock:
            remaining=self.blocked_until-monotonic()
            if remaining>0 and self.blocked_status is not None:
                status=self.blocked_status
                raise DeepSeekRejected(status,self._account_failures[status],round(remaining,2))
        response=self.client.post(self.endpoint,json=payload)
        status=response.status_code
        if status in self._account_failures:
            delay=60.0
            if status==429:
                try:delay=max(1,float(response.headers.get('Retry-After','10')))
                except ValueError:delay=10.0
            with self.lock:
                self.blocked_until=max(self.blocked_until,monotonic()+delay)
                self.blocked_status=status
            raise DeepSeekRejected(status,self._account_failures[status],delay)
        if status>=400:raise DeepSeekRejected(status,'provider_http_error')
        response.raise_for_status()
        return response.json()
