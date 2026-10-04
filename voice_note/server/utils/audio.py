from dataclasses import dataclass, field

# pyaudio format constants; kept identical to pyaudio's values, so audio configs stay
# compatible across the wire with the clients, which do use pyaudio.
PA_FLOAT32 = 1
PA_INT16 = 8

_SAMPLE_SIZES = {PA_FLOAT32: 4, PA_INT16: 2}


@dataclass
class AudioConfig:
    format: int
    channels: int
    rate: int
    sample_size: int = field(init=False)
    bytes_per_second: int = field(init=False)

    def __post_init__(self):
        try:
            self.sample_size = _SAMPLE_SIZES[self.format]
        except KeyError:
            raise ValueError(f'Unsupported audio format: {self.format}')
        self.bytes_per_second = self.rate * self.sample_size
