from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from server import myqueue
from server.instance import ExecutorInstance, Executors


class _FakeRequest:
    def __init__(self, disconnected: bool = False):
        self._disconnected = disconnected

    async def is_disconnected(self) -> bool:
        return self._disconnected


class _FakeExecutor(ExecutorInstance):
    async def sent(self, image, config):
        return 'ok'

    async def sent_stream(self, image, config, sender):
        sender(0, b'ok')


@pytest.mark.asyncio
async def test_remove_missing_task_returns_false(monkeypatch):
    queue = myqueue.TaskQueue()
    task = myqueue.QueueElement(_FakeRequest(), None, SimpleNamespace(), 0)
    assert await queue.remove(task) is False


@pytest.mark.asyncio
async def test_wait_in_queue_frees_executor_if_task_removed_while_acquiring(monkeypatch):
    queue = myqueue.TaskQueue()
    executors = Executors()
    exec_inst = _FakeExecutor(ip='127.0.0.1', port=8000)
    executors.register(exec_inst)
    monkeypatch.setattr(myqueue, 'task_queue', queue)
    monkeypatch.setattr(myqueue, 'executor_instances', executors)

    req = _FakeRequest(disconnected=False)
    task = myqueue.QueueElement(req, None, SimpleNamespace(), 0)
    queue.add_task(task)

    orig_find = executors.find_executor

    async def find_after_disconnect():
        # Simulate another coroutine removing the task via update_event()
        # after is_client_disconnected() returned False.
        queue.queue.remove(task)
        return await orig_find()

    monkeypatch.setattr(executors, 'find_executor', find_after_disconnect)

    with pytest.raises(HTTPException) as exc_info:
        await myqueue.wait_in_queue(task, None)

    assert exc_info.value.status_code == 500
    assert exec_inst.busy is False
    assert executors.free_executors() == 1


@pytest.mark.asyncio
async def test_wait_in_queue_stream_frees_executor_if_task_removed_while_acquiring(monkeypatch):
    queue = myqueue.TaskQueue()
    executors = Executors()
    exec_inst = _FakeExecutor(ip='127.0.0.1', port=8000)
    executors.register(exec_inst)
    monkeypatch.setattr(myqueue, 'task_queue', queue)
    monkeypatch.setattr(myqueue, 'executor_instances', executors)

    req = _FakeRequest(disconnected=False)
    task = myqueue.QueueElement(req, None, SimpleNamespace(), 0)
    queue.add_task(task)

    orig_find = executors.find_executor

    async def find_after_disconnect():
        queue.queue.remove(task)
        return await orig_find()

    monkeypatch.setattr(executors, 'find_executor', find_after_disconnect)

    events = []
    await myqueue.wait_in_queue(task, lambda code, data: events.append((code, data)))

    assert exec_inst.busy is False
    assert executors.free_executors() == 1
    assert all(code != 4 for code, _ in events)
