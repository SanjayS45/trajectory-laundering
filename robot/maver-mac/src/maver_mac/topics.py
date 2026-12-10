"""macOS versions of hexfellow-deploy's shared-memory topics.

A deploy topic (``JsonTopic``, ``FeedbackTopic``, ...) encodes a message into a
fixed numpy array and stores it in one shared-memory segment guarded by a POSIX
named semaphore. Two parts of that storage layer do not work on macOS:

* ``posix_ipc`` cannot wait on a semaphore with a timeout (no ``sem_timedwait``),
  and deploy's loops pass timeouts such as 1 ms everywhere;
* macOS limits semaphore and shared-memory names to 31 characters, which
  deploy's names exceed.

``mac_topic(cls)`` builds a subclass of a deploy topic class that keeps all of
its message encoding, decoding and validation, and replaces only the storage
layer: a short random segment name and a ``multiprocessing`` lock, whose timed
acquire works on macOS. The lock is created in the parent and handed to child
processes when they are spawned; each child re-attaches to the segment by name.
"""
from contextlib import contextmanager
from importlib import import_module
import multiprocessing as mp
from multiprocessing import shared_memory
import uuid

import numpy as np

_SPAWN = mp.get_context("spawn")
_classes = {}


class MacStorage:
    """Mixin placed before a deploy topic class in the MRO."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Readable topic name for logs; the segment gets a short unique name.
        self.topic_name = self._name
        self._name = "mm_" + uuid.uuid4().hex[:16]
        self._mac_lock = _SPAWN.Lock()

    # -- lifecycle ---------------------------------------------------------
    def initialize(self):
        if self._create:
            self._shm = shared_memory.SharedMemory(name=self._name, create=True, size=self._size)
            # macOS rounds segments up to a page; zero all of it.
            self._shm.buf[:] = bytes(len(self._shm.buf))  # timestamp 0 means "never written"
        else:
            # Spawned children share the parent's resource tracker, so attaching
            # here only re-adds a name the owner already registered; the owner
            # unlinks (and unregisters) it at the end of the session.
            self._shm = shared_memory.SharedMemory(name=self._name, create=False)
            if self._shm.size < self._size:
                raise ValueError(f"attach size mismatch for topic {self.topic_name}")
        self._array = np.ndarray(self._shape, dtype=self._dtype,
                                 buffer=self._shm.buf[self._timestamp_size:])
        self._initialized = True
        return True

    def clean_up(self):
        if getattr(self, "_shm", None) is not None:
            self._array = None
            self._shm.close()
            if self._create:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass
            self._shm = None
        self._cleaned_up = True
        return True

    @contextmanager
    def _hold(self, timeout):
        if getattr(self, "_shm", None) is None:
            self.initialize()
        if timeout is None:
            acquired = self._mac_lock.acquire()
        else:
            acquired = self._mac_lock.acquire(True, max(0.0, float(timeout)))
        if not acquired:
            yield False
            return
        try:
            yield True
        finally:
            self._mac_lock.release()

    # -- hand-over to spawned processes -------------------------------------
    def __getstate__(self):
        state = dict(self.__dict__)
        state["_shm"] = None
        state["_array"] = None
        state["_create"] = False  # the receiver attaches; it never owns or unlinks
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # deploy's send() checks the array shape before taking the lock, so the
        # segment must be mapped as soon as the topic arrives in the child.
        self.initialize()


def mac_topic(cls):
    """Return (and cache) the macOS subclass of a deploy topic class."""
    if cls not in _classes:
        _classes[cls] = type("Mac" + cls.__name__, (MacStorage, cls),
                             {"__module__": __name__, "__qualname__": "Mac" + cls.__name__})
        globals()["Mac" + cls.__name__] = _classes[cls]
    return _classes[cls]


def resolve(path):
    module, _, name = path.rpartition(".")
    return getattr(import_module(module), name)


def make(kind, name, **kwargs):
    """Hydra target: ``kind`` is the deploy topic class path, e.g. hexfellow_deploy.topics.JsonTopic."""
    topic = mac_topic(resolve(kind))(name, **kwargs)
    topic.initialize()
    return topic


def __getattr__(name):
    # Lets pickle find Mac* classes in a freshly spawned process.
    if name.startswith("Mac"):
        for path in ("hexfellow_deploy.topics", "hexfellow_deploy.control_topics"):
            module = import_module(path)
            if hasattr(module, name[3:]):
                return mac_topic(getattr(module, name[3:]))
    raise AttributeError(name)
