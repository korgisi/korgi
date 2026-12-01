"""Fan-out of a run's chunks to late, slow and reconnecting subscribers."""

import asyncio
import unittest

from src.runs.broadcaster import RunBroadcaster


async def collect(broadcaster: RunBroadcaster) -> list:
    return [chunk async for chunk in broadcaster.subscribe()]


class TestRunBroadcaster(unittest.IsolatedAsyncioTestCase):
    async def test_late_subscriber_replays_from_the_start_then_follows(self) -> None:
        broadcaster = RunBroadcaster()
        broadcaster.publish("a")
        broadcaster.publish("b")
        reader = asyncio.create_task(collect(broadcaster))
        await asyncio.sleep(0)
        broadcaster.publish("c")
        broadcaster.close()
        self.assertEqual(await reader, ["a", "b", "c"])

    async def test_every_subscriber_gets_every_chunk(self) -> None:
        broadcaster = RunBroadcaster()
        readers = [asyncio.create_task(collect(broadcaster)) for _ in range(3)]
        await asyncio.sleep(0)
        self.assertEqual(broadcaster.subscriber_count, 3)
        for chunk in "xyz":
            broadcaster.publish(chunk)
            await asyncio.sleep(0)
        broadcaster.close()
        for reader in readers:
            self.assertEqual(await reader, ["x", "y", "z"])
        self.assertEqual(broadcaster.subscriber_count, 0)

    async def test_a_closed_run_still_replays_its_buffer(self) -> None:
        broadcaster = RunBroadcaster()
        broadcaster.publish("a")
        broadcaster.close()
        broadcaster.publish("ignored")
        self.assertEqual(await collect(broadcaster), ["a"])
        self.assertEqual(await collect(broadcaster), ["a"])
        self.assertTrue(broadcaster.closed)

    async def test_a_slow_reader_never_blocks_the_publisher(self) -> None:
        broadcaster = RunBroadcaster()
        stream = broadcaster.subscribe()
        for i in range(1000):
            broadcaster.publish(str(i))
        broadcaster.close()
        self.assertEqual(len([c async for c in stream]), 1000)

    async def test_buffer_is_bounded_and_keeps_the_newest_chunks(self) -> None:
        broadcaster = RunBroadcaster(max_chunks=3)
        for chunk in "abcde":
            broadcaster.publish(chunk)
        broadcaster.close()
        self.assertEqual(await collect(broadcaster), ["c", "d", "e"])
        self.assertEqual(broadcaster.last_chunk, "e")

    async def test_a_reader_that_falls_behind_the_buffer_skips_ahead(self) -> None:
        broadcaster = RunBroadcaster(max_chunks=2)
        broadcaster.publish("a")
        stream = broadcaster.subscribe()
        self.assertEqual(await anext(stream), "a")
        for chunk in "bcd":
            broadcaster.publish(chunk)
        broadcaster.close()
        self.assertEqual([c async for c in stream], ["c", "d"])

    async def test_idle_subscriber_gets_heartbeats(self) -> None:
        broadcaster = RunBroadcaster()
        stream = broadcaster.subscribe(idle_timeout=0.01)
        self.assertIsNone(await anext(stream))
        broadcaster.publish("a")
        self.assertEqual(await anext(stream), "a")
        broadcaster.close()
        self.assertEqual([c async for c in stream], [])

    async def test_leaving_early_releases_the_subscriber(self) -> None:
        broadcaster = RunBroadcaster()
        broadcaster.publish("a")
        stream = broadcaster.subscribe()
        await anext(stream)
        self.assertEqual(broadcaster.subscriber_count, 1)
        await stream.aclose()
        self.assertEqual(broadcaster.subscriber_count, 0)
        broadcaster.publish("b")


if __name__ == "__main__":
    unittest.main()
