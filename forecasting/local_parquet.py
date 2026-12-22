"""Read the flat Parquet columns used by Statement 1 on an offline Linux host.

Supports the supplied files' Compact Thrift metadata, uncompressed/Zstandard
Data Page V1, required/optional flat columns, and plain/dictionary encodings.
Install PyArrow for general Parquet support and for writing Parquet predictions.
"""
import ctypes
from functools import lru_cache
import struct

import numpy as np


class Compact:
    def __init__(self, data, offset=0):
        self.data = data
        self.offset = offset

    def take(self, size):
        end = self.offset + size
        if end > len(self.data):
            raise ValueError("Truncated Parquet input")
        block = self.data[self.offset:end]
        self.offset = end
        return block

    def byte(self):
        return self.take(1)[0]

    def unsigned(self):
        result = 0
        for shift in range(0, 70, 7):
            byte = self.byte()
            result |= (byte & 127) << shift
            if byte < 128:
                return result
        raise ValueError("Invalid variable-length integer")

    def integer(self):
        raw = self.unsigned()
        return (raw >> 1) ^ -(raw & 1)

    def value(self, kind):
        if kind in (1, 2):
            return kind == 1
        if kind == 3:
            return self.byte()
        if kind in (4, 5, 6):
            return self.integer()
        if kind == 7:
            return struct.unpack("<d", self.take(8))[0]
        if kind == 8:
            return self.take(self.unsigned())
        if kind in (9, 10):
            tag = self.byte()
            count, element = tag >> 4, tag & 15
            count = self.unsigned() if count == 15 else count
            return [self.value(self.byte() if element in (1, 2) else element)
                    for _ in range(count)]
        if kind == 11:
            count = self.unsigned()
            if not count:
                return {}
            kinds = self.byte()
            return {self.value(kinds >> 4): self.value(kinds & 15) for _ in range(count)}
        if kind == 12:
            return self.record()
        raise ValueError(f"Unsupported Compact type {kind}")

    def record(self):
        fields = {}
        last = 0
        while tag := self.byte():
            delta, kind = tag >> 4, tag & 15
            last = last + delta if delta else self.integer()
            fields[last] = self.value(kind)
        return fields


@lru_cache(maxsize=1)
def zstd():
    library = ctypes.CDLL("libzstd.so.1")
    function = library.ZSTD_decompress
    function.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t)
    function.restype = ctypes.c_size_t
    return function


def uncompress(data, size, codec):
    if codec == 0 and len(data) == size:
        return data
    if codec == 6:
        output = ctypes.create_string_buffer(size)
        if zstd()(output, size, data, len(data)) == size:
            return output.raw
    raise ValueError(f"Unsupported or invalid Parquet compression {codec}")


def unpack_runs(data, width, count):
    cursor = Compact(data)
    result = np.empty(count, dtype=np.uint32)
    position = 0
    powers = 1 << np.arange(width, dtype=np.uint32)
    while position < count:
        tag = cursor.unsigned()
        length = tag >> 1
        if not length:
            raise ValueError("Invalid Parquet RLE run")
        if tag & 1:
            fragment = cursor.take(length * width)
            end = min(count, position + length * 8)
            if width:
                bits = np.unpackbits(np.frombuffer(fragment, np.uint8), bitorder="little")
                packed = bits.reshape(-1, width)[:end - position]
                result[position:end] = packed @ powers
            else:
                result[position:end] = 0
        else:
            end = position + length
            if end > count:
                raise ValueError("Too many Parquet RLE values")
            result[position:end] = int.from_bytes(cursor.take((width + 7) // 8), "little")
        position = end
    if cursor.offset != len(data):
        raise ValueError("Unexpected trailing Parquet RLE bytes")
    return result


def plain(data, physical_type, count):
    if physical_type == 6:
        cursor = Compact(data)
        result = []
        for _ in range(count):
            size = struct.unpack("<I", cursor.take(4))[0]
            result.append(cursor.take(size).decode("utf-8"))
        if cursor.offset != len(data):
            raise ValueError("Unexpected trailing Parquet string bytes")
        return np.asarray(result, dtype=object)
    numeric = np.frombuffer(data, {1: "<i4", 2: "<i8", 4: "<f4", 5: "<f8"}[physical_type])
    if len(numeric) != count:
        raise ValueError("Parquet numeric page row count mismatch")
    return numeric


def read_column(payload, metadata, field, rows):
    cursor = Compact(payload, min(metadata[9], metadata.get(11, metadata[9])))
    dictionary = None
    decoded = 0
    pages = []
    while decoded < rows:
        header = cursor.record()
        raw = uncompress(cursor.take(header[3]), header[2], metadata[4])
        page = header[1]
        if page == 2:
            dictionary = plain(raw, metadata[1], header[7][1])
            continue
        if page != 0:
            raise ValueError(f"Unsupported Parquet page type {page}")
        count, encoding, definition_encoding, _ = (header[5][i] for i in (1, 2, 3, 4))
        if not count:
            raise ValueError("Empty Parquet data page")
        if field[3] == 1:
            if definition_encoding != 3:
                raise ValueError("Unsupported Parquet definition-level encoding")
            size = struct.unpack_from("<I", raw)[0]
            levels = unpack_runs(raw[4:4 + size], 1, count)
            if np.any(levels != 1):
                raise ValueError("Null challenge key or label")
            raw = raw[4 + size:]
        elif field[3] != 0:
            raise ValueError("Unsupported Parquet field repetition")
        if encoding == 0:
            values = plain(raw, metadata[1], count)
        elif encoding in (2, 8) and dictionary is not None:
            values = dictionary[unpack_runs(raw[1:], raw[0], count)]
        else:
            raise ValueError(f"Unsupported Parquet value encoding {encoding}")
        pages.append(values)
        decoded += count
    if decoded != rows or decoded != metadata[5]:
        raise ValueError("Parquet row-group count mismatch")
    return np.concatenate(pages)


def read(path, columns):
    payload = path.read_bytes()
    if payload[:4] != b"PAR1" or payload[-4:] != b"PAR1":
        raise ValueError(f"Invalid Parquet: {path.name}")
    footer_size = struct.unpack_from("<I", payload, len(payload) - 8)[0]
    metadata = Compact(payload, len(payload) - footer_size - 8).record()
    fields = {field[4].decode("utf-8"): field for field in metadata[2][1:]}
    collected = {name: [] for name in columns}
    for group in metadata[4]:
        for chunk in group[1]:
            info = chunk[3]
            (name,) = (field.decode("utf-8") for field in info[3])
            if name in collected:
                collected[name].append(read_column(payload, info, fields[name], group[3]))
    result = {name: np.concatenate(blocks) for name, blocks in collected.items()}
    if any(len(values) != metadata[3] for values in result.values()):
        raise ValueError("Parquet total row count mismatch")
    if "INTERVAL_END_TIME" in result:
        field = fields["INTERVAL_END_TIME"]
        if field.get(6) != 10:
            raise ValueError("Expected an IST-naive microsecond timestamp")
        result["INTERVAL_END_TIME"] = result["INTERVAL_END_TIME"].astype("datetime64[us]")
    return result
