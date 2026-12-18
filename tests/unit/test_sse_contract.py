import json

import pytest

from app.sse import StreamProtocolError, StreamState, iter_events
from tests.fixtures.agent_stream import CASES, COMMIT, DELTA, DONE, START
from tools.eval_runner import _stream_completion


def frames(*events):
    return [{"event": name, "data": data} for name, data in events]


@pytest.mark.parametrize("case,events,success", CASES)
def test_shared_state_and_eval_agree(case, events, success):
    state = StreamState()
    actual = False
    try:
        for name, data in events:
            state.feed(name, data)
        actual = state.finish()[0]
    except StreamProtocolError:
        pass
    assert actual is success
    assert _stream_completion(frames(*events))[0] is success


def test_eof_does_not_dispatch_an_unterminated_event():
    with pytest.raises(StreamProtocolError, match="unterminated"):
        list(iter_events(["event: done", 'data: {"status":"completed"}']))
    payload = "".join(
        f"event: {name}\ndata: {json.dumps(data)}\n\n"
        for name, data in [START, DELTA, COMMIT, DONE]
    )
    assert list(iter_events(payload.splitlines())) == [START, DELTA, COMMIT, DONE]
