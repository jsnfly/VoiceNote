import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from moshi.models.tts import StateMachine, TokenIds, script_to_entries

from server.tts.tts import AsyncTTSGenerator, _ends_segment


@pytest.fixture
def generator():
    """Run Moshi's real text state machine with a deterministic CPU-only audio source."""
    machine = StateMachine(TokenIds(100), second_stream_ahead=2)
    tokenizer = SimpleNamespace(encode=lambda word: [10])
    mimi = SimpleNamespace(frame_rate=2, frame_size=1, streaming=Mock(return_value=nullcontext()),
                           decode=lambda codes: codes.float())
    model = SimpleNamespace(
        machine=machine, tokenizer=tokenizer, mimi=mimi, delay_steps=2, final_padding=2,
        lm=SimpleNamespace(device='cpu', n_q=1, dep_q=1, condition_provider=Mock()),
        prepare_script=lambda script, **kwargs: script_to_entries(
            tokenizer, machine.token_ids, mimi.frame_rate, script, **kwargs),
    )
    gen = AsyncTTSGenerator(model, None)

    def step(inputs):
        gen._on_text_hook(torch.tensor([machine.token_ids.new_word]))
        return torch.tensor([[[0], [-1 if gen.offset < model.delay_steps else 1]]])

    gen._create_lm_gen = lambda: SimpleNamespace(streaming=lambda **kwargs: nullcontext(), step=step)
    return gen


def test_segment_boundaries():
    assert not _ends_segment('Short.', 17)
    assert _ends_segment('“Really?”', 18)
    assert not _ends_segment('pause,', 22)
    assert _ends_segment('pause,', 23)
    assert not _ends_segment('plain', 26)
    assert _ends_segment('plain', 27)


async def test_word_fragments_and_final_word(generator):
    await generator.add_text('the syl')
    assert generator.text_queue.get_nowait() == 'the'
    assert generator.text_queue.empty()
    await generator.add_text('logisms')
    await generator.add_text('.\nIt')
    await generator.add_text("'s\tfine")
    await generator.finish()
    assert [generator.text_queue.get_nowait() for _ in range(4)] == ['syllogisms.', "It's", 'fine', None]


@pytest.mark.parametrize('text, streams', [(' \n', 0), ('word ' * 21 + 'end.', 1)])
async def test_finish_does_not_start_an_empty_segment(generator, text, streams):
    await generator.start()
    await generator.add_text(text)
    await generator.finish()
    await asyncio.wait_for(generator.generation_task, timeout=2)
    assert generator.tts_model.mimi.streaming.call_count == streams
    assert (await generator.get_audio_chunk() is None) == (streams == 0)


async def test_segmented_response(generator):
    sentences = [' '.join(f'word{i}' for i in range(22)) + '.', ' '.join(['long'] * 40), 'end']
    states = []
    new_state = generator.tts_model.machine.new_state

    def record_state(entries):
        states.append(new_state(entries))
        return states[-1]

    generator.tts_model.machine.new_state = record_state
    await generator.start()
    await generator.add_text(' '.join(sentences))
    await generator.finish()
    await asyncio.wait_for(generator.generation_task, timeout=2)

    segments = [[word for word, _ in state.transcript] for state in states]
    assert len(segments) == generator.tts_model.mimi.streaming.call_count == 3
    assert segments[0] == sentences[0].split()
    assert [word for segment in segments for word in segment] == ' '.join(sentences).split()
    frames = []
    while (frame := generator.audio_queue.get_nowait()) is not None:
        frames.append(frame.item())
    assert generator.audio_queue.empty()
    delay = generator.tts_model.delay_steps
    assert all(frames)  # No synthetic silence at startup or between segments.
    total = sum(state.end_step + generator._flush_frames for state in states)
    assert len(frames) == total - delay * len(states)


async def test_text_gap_keeps_response_open(generator):
    await generator.start()
    await generator.add_text('First ')
    async with asyncio.timeout(2):
        while generator.state is None or generator.state.end_step is None:
            await generator.get_audio_chunk()
        while generator.offset < generator.state.end_step + generator._flush_frames:
            await generator.get_audio_chunk()
        assert not generator.generation_task.done()
        await generator.add_text('last.')
        await generator.finish()
        await generator.generation_task
    assert [word for word, _ in generator.state.transcript] == ['First', 'last.']


async def test_streaming_and_interruption(generator):
    await generator.start()
    await generator.add_text('old par')
    assert await asyncio.wait_for(generator.get_audio_chunk(), timeout=2) is not None
    await generator.restart()
    await generator.add_text('new ')
    await generator.finish()
    await asyncio.wait_for(generator.generation_task, timeout=2)
    assert [word for word, _ in generator.state.transcript] == ['new']
