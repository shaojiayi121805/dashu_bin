// GJ-GJB v1.0 (ABI-01/ABI-02) - stable binary container, checksum, version
// negotiation, and legacy v0.2 (GJ02) compatibility envelope.
//
// GJB1 layout (all integers little-endian):
//   offset size field
//   0      4    magic "GJB1"
//   4      2    formatMajor (1)
//   6      2    formatMinor (0)
//   8      2    isaVersion  (2 = GJ-ISA v0.2 instruction encoding)
//   10     1    endian (1 = little)
//   11     1    headerSize (48)
//   12     4    flags (0)
//   16     4    sectionCount (4)
//   20     4    totalSize
//   24     4    payloadSize
//   28     4    checksum (CRC-32 over whole file with bytes 28..31 as zero)
//   32     2    minReaderMajor (1)
//   34     2    minReaderMinor (0)
//   36     4    reserved0 (0)
//   40     8    reserved1 (0)
//   section table at 48, 4 x 16 bytes: id u32, flags u32, offset u32, length u32
//   section ids in canonical order: 1 CODE, 2 CONST, 3 STRING, 4 DEBUG
//
// Legacy GJ02 layout (v0.2-compatible envelope, little-endian):
//   0  4 "GJ02"; 4 u16 version=2; 6 u16 headerSize=32; 8 u32 codeCount;
//   12 u32 constCount; 16 u32 strCount; 20 u32 totalSize;
//   24 u32 checksum (CRC-32 with bytes 24..27 as zero); 28 u32 reserved=0.
//   body: code words (8 bytes each), consts (8 bytes each),
//         strings (u32 length + bytes each).
#ifndef GJ_GJB_H
#define GJ_GJB_H

#include "../isa/gj_isa.h"
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace gjgjb {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

enum Err : int {
    OK = 0,
    BAD_MAGIC = 1,
    TRUNCATED = 2,
    BAD_SIZE = 3,
    BAD_HEADER = 4,
    BAD_FLAGS = 5,
    BAD_ENDIAN = 6,
    UNSUPPORTED_VERSION = 7,
    BAD_SECTION_TABLE = 8,
    UNKNOWN_SECTION = 9,
    DUPLICATE_SECTION = 10,
    MISSING_SECTION = 11,
    BAD_CHECKSUM = 12,
    BAD_CODE = 13,
    BAD_CONST = 14,
    BAD_STRING = 15,
    BAD_DEBUG = 16,
    VERIFY_FAILED = 17,
    IO_ERROR = 18,
    // v0.2 loader error code when handed a newer container/version.
    LEGACY_REJECTS_NEWER = 21,
};

struct Status {
    int code = OK;
    std::string message;
    bool ok() const { return code == OK; }
};

inline Status mk(int code, const std::string &msg) { return Status{code, msg}; }

struct GjbImage {
    bool legacyV02 = false;
    u16 formatMajor = 0;
    u16 formatMinor = 0;
    u16 isaVersion = 0;
    u16 minReaderMajor = 0;
    u16 minReaderMinor = 0;
    u32 flags = 0;
    gjisa::Module mod;
    std::string debug;
};

inline constexpr size_t kGjbHeaderSize = 48;
inline constexpr size_t kGjbSectionEntrySize = 16;
inline constexpr size_t kGjbSectionCount = 4;
inline constexpr size_t kLegacyHeaderSize = 32;
inline constexpr u32 kGjbFormatMajor = 1;
inline constexpr u32 kGjbFormatMinor = 0;
inline constexpr u32 kGjbIsaVersion = 2;
inline constexpr u32 kGjbMinReaderMajor = 1;
inline constexpr u32 kGjbMinReaderMinor = 0;
inline constexpr u32 kMaxTotalSize = 64u * 1024u * 1024u;
inline constexpr size_t kMaxDebugSize = 1024u * 1024u;
inline constexpr size_t kMaxStringLen = 1024u * 1024u;

inline void putU16(std::vector<u8> &b, size_t off, u16 v) {
    b[off] = (u8)(v & 0xff);
    b[off + 1] = (u8)((v >> 8) & 0xff);
}
inline void putU32(std::vector<u8> &b, size_t off, u32 v) {
    b[off] = (u8)(v & 0xff);
    b[off + 1] = (u8)((v >> 8) & 0xff);
    b[off + 2] = (u8)((v >> 16) & 0xff);
    b[off + 3] = (u8)((v >> 24) & 0xff);
}
inline void putU64(std::vector<u8> &b, size_t off, u64 v) {
    for (int i = 0; i < 8; i++) b[off + i] = (u8)((v >> (8 * i)) & 0xff);
}
inline u16 getU16(const std::vector<u8> &b, size_t off) {
    return (u16)((u16)b[off] | ((u16)b[off + 1] << 8));
}
inline u32 getU32(const std::vector<u8> &b, size_t off) {
    return (u32)b[off] | ((u32)b[off + 1] << 8) | ((u32)b[off + 2] << 16) | ((u32)b[off + 3] << 24);
}
inline u64 getU64(const std::vector<u8> &b, size_t off) {
    u64 v = 0;
    for (int i = 0; i < 8; i++) v |= ((u64)b[off + i]) << (8 * i);
    return v;
}

inline u32 crc32WithZeroField(const std::vector<u8> &b, size_t zeroOff) {
    static bool init = false;
    static u32 table[256];
    if (!init) {
        for (u32 i = 0; i < 256; i++) {
            u32 c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        init = true;
    }
    u32 c = 0xFFFFFFFFu;
    for (size_t i = 0; i < b.size(); i++) {
        u8 x = (i >= zeroOff && i < zeroOff + 4) ? 0 : b[i];
        c = table[(c ^ x) & 0xff] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

inline bool validDecimalBigintString(const std::string &s) {
    if (s.empty()) return false;
    size_t i = 0;
    if (s[0] == '-') {
        if (s.size() == 1) return false;
        i = 1;
    }
    for (; i < s.size(); i++) if (s[i] < '0' || s[i] > '9') return false;
    try { gjbin::BigInt t(s); (void)t; } catch (...) { return false; }
    return true;
}

inline bool validateDebugBytes(const std::string &s) {
    if (s.size() > kMaxDebugSize) return false;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '\n' || c == '\r' || c == '\t') continue;
        if (c < 0x20 || c == 0x7f) return false;
    }
    return true;
}

inline Status encodeStrings(const std::vector<std::string> &strs, std::vector<u8> &out) {
    if (strs.size() > 65536) return mk(BAD_STRING, "string pool exceeds 65536 entries");
    for (const auto &s : strs) {
        if (!validDecimalBigintString(s))
            return mk(BAD_STRING, "invalid bigint string in pool: '" + s + "'");
        if (s.size() > kMaxStringLen) return mk(BAD_STRING, "string literal exceeds 1 MiB");
        size_t old = out.size();
        out.resize(old + 4 + s.size());
        putU32(out, old, (u32)s.size());
        for (size_t i = 0; i < s.size(); i++) out[old + 4 + i] = (u8)s[i];
    }
    return mk(OK, "");
}

inline Status decodeStrings(const std::vector<u8> &b, size_t off, size_t len,
                            std::vector<std::string> &out) {
    size_t p = off, end = off + len;
    while (p < end) {
        if (end - p < 4) return mk(BAD_STRING, "truncated string length prefix");
        u32 n = getU32(b, p); p += 4;
        if (n == 0 || n > kMaxStringLen) return mk(BAD_STRING, "invalid string length " + std::to_string(n));
        if ((size_t)n > end - p) return mk(BAD_STRING, "truncated string payload");
        std::string s;
        s.resize(n);
        for (u32 i = 0; i < n; i++) s[i] = (char)b[p + i];
        p += n;
        if (!validDecimalBigintString(s))
            return mk(BAD_STRING, "invalid bigint string in pool");
        if (out.size() >= 65536) return mk(BAD_STRING, "string pool exceeds 65536 entries");
        out.push_back(s);
    }
    return mk(OK, "");
}

inline Status verifyDecoded(const gjisa::Module &mod, const Status &prev) {
    if (!prev.ok()) return prev;
    std::string verr = gjisa::verifyModule(mod);
    if (!verr.empty()) return mk(VERIFY_FAILED, verr);
    return mk(OK, "");
}

// ---------------------------------------------------------------------------
// GJB1 encode/decode
// ---------------------------------------------------------------------------
inline Status gjbEncode(const gjisa::Module &mod, const std::string &debug,
                        std::vector<u8> &out) {
    out.clear();
    std::string verr = gjisa::verifyModule(mod);
    if (!verr.empty()) return mk(VERIFY_FAILED, verr);
    if (!validateDebugBytes(debug)) return mk(BAD_DEBUG, "debug section contains disallowed control bytes or exceeds 1 MiB");
    if (mod.code.empty()) return mk(BAD_CODE, "empty code section");

    std::vector<u8> codeBytes(mod.code.size() * 8);
    for (size_t i = 0; i < mod.code.size(); i++) putU64(codeBytes, i * 8, gjisa::encode(mod.code[i]));
    std::vector<u8> constBytes(mod.consts.size() * 8);
    for (size_t i = 0; i < mod.consts.size(); i++) putU64(constBytes, i * 8, mod.consts[i]);
    std::vector<u8> strBytes;
    Status st = encodeStrings(mod.strs, strBytes);
    if (!st.ok()) return st;
    std::vector<u8> debugBytes(debug.begin(), debug.end());

    size_t payload = codeBytes.size() + constBytes.size() + strBytes.size() + debugBytes.size();
    size_t total = kGjbHeaderSize + kGjbSectionCount * kGjbSectionEntrySize + payload;
    if (payload > std::numeric_limits<u32>::max() || total > kMaxTotalSize)
        return mk(BAD_SIZE, "GJB image exceeds 64 MiB limit");
    out.assign(total, 0);
    out[0] = 'G'; out[1] = 'J'; out[2] = 'B'; out[3] = '1';
    putU16(out, 4, (u16)kGjbFormatMajor);
    putU16(out, 6, (u16)kGjbFormatMinor);
    putU16(out, 8, (u16)kGjbIsaVersion);
    out[10] = 1; // little-endian
    out[11] = (u8)kGjbHeaderSize;
    putU32(out, 12, 0); // flags
    putU32(out, 16, (u32)kGjbSectionCount);
    putU32(out, 20, (u32)total);
    putU32(out, 24, (u32)payload);
    putU32(out, 28, 0);
    putU16(out, 32, (u16)kGjbMinReaderMajor);
    putU16(out, 34, (u16)kGjbMinReaderMinor);
    putU32(out, 36, 0);
    putU64(out, 40, 0);

    size_t tab = kGjbHeaderSize;
    u32 off = 0;
    const u32 lens[4] = {(u32)codeBytes.size(), (u32)constBytes.size(),
                         (u32)strBytes.size(), (u32)debugBytes.size()};
    for (u32 i = 0; i < 4; i++) {
        size_t e = tab + i * kGjbSectionEntrySize;
        putU32(out, e, i + 1);        // id
        putU32(out, e + 4, 0);        // section flags
        putU32(out, e + 8, off);      // offset in payload
        putU32(out, e + 12, lens[i]); // length
        off += lens[i];
    }
    size_t p = tab + kGjbSectionCount * kGjbSectionEntrySize;
    auto append = [&](const std::vector<u8> &v) {
        for (size_t i = 0; i < v.size(); i++) out[p + i] = v[i];
        p += v.size();
    };
    append(codeBytes); append(constBytes); append(strBytes); append(debugBytes);
    u32 crc = crc32WithZeroField(out, 28);
    putU32(out, 28, crc);
    return mk(OK, "");
}

inline Status gjbDecode(const std::vector<u8> &in, GjbImage &img) {
    img = GjbImage();
    if (in.size() < 4) return mk(TRUNCATED, "input shorter than magic");
    if (in[0] != 'G' || in[1] != 'J' || in[2] != 'B' || in[3] != '1')
        return mk(BAD_MAGIC, "bad GJB magic (expected GJB1)");
    if (in.size() < kGjbHeaderSize) return mk(TRUNCATED, "truncated GJB header (need 48 bytes)");

    u16 fmaj = getU16(in, 4), fmin = getU16(in, 6);
    u16 isa = getU16(in, 8);
    u8 endian = in[10], hdrSize = in[11];
    u32 flags = getU32(in, 12), secCount = getU32(in, 16);
    u32 total = getU32(in, 20), payload = getU32(in, 24), crc = getU32(in, 28);
    u16 rMaj = getU16(in, 32), rMin = getU16(in, 34);
    u32 res0 = getU32(in, 36);
    u64 res1 = getU64(in, 40);

    if (fmaj != kGjbFormatMajor || fmin > kGjbFormatMinor)
        return mk(UNSUPPORTED_VERSION, "unsupported GJB format version " + std::to_string(fmaj) + "." +
                                          std::to_string(fmin) + " (reader supports 1.0)");
    if (rMaj > kGjbMinReaderMajor || (rMaj == kGjbMinReaderMajor && rMin > kGjbMinReaderMinor))
        return mk(UNSUPPORTED_VERSION, "image requires reader " + std::to_string(rMaj) + "." +
                                          std::to_string(rMin) + "; this reader is 1.0");
    if (isa != kGjbIsaVersion)
        return mk(UNSUPPORTED_VERSION, "unsupported ISA version " + std::to_string(isa) + " (expected 2)");
    if (endian != 1) return mk(BAD_ENDIAN, "unsupported endian marker " + std::to_string(endian));
    if (hdrSize != kGjbHeaderSize) return mk(BAD_HEADER, "bad headerSize " + std::to_string(hdrSize));
    if (flags != 0) return mk(BAD_FLAGS, "unsupported header flags 0x" + std::to_string(flags));
    if (res0 != 0 || res1 != 0) return mk(BAD_HEADER, "non-zero reserved header field");
    if (secCount < kGjbSectionCount)
        return mk(MISSING_SECTION, "missing required sections: sectionCount=" + std::to_string(secCount) + " (need 4)");
    if (secCount > kGjbSectionCount)
        return mk(BAD_SECTION_TABLE, "sectionCount must be 4, got " + std::to_string(secCount));
    if (total > kMaxTotalSize) return mk(BAD_SIZE, "declared totalSize exceeds 64 MiB limit");
    if (total > in.size()) return mk(TRUNCATED, "file shorter than declared totalSize");
    if (total < in.size()) return mk(BAD_SIZE, "trailing bytes after declared totalSize");
    size_t tableEnd = kGjbHeaderSize + (size_t)secCount * kGjbSectionEntrySize;
    if (total < tableEnd) return mk(BAD_SIZE, "totalSize smaller than header + section table");
    if (payload != total - tableEnd) return mk(BAD_SIZE, "payloadSize does not match totalSize");

    u32 calc = crc32WithZeroField(in, 28);
    if (calc != crc) return mk(BAD_CHECKSUM, "GJB checksum mismatch");

    struct Sec { u32 id, flags, off, len; };
    Sec secs[4];
    bool seen[5] = {false, false, false, false, false};
    u64 cur = 0;
    for (size_t i = 0; i < 4; i++) {
        size_t e = kGjbHeaderSize + i * kGjbSectionEntrySize;
        Sec s{getU32(in, e), getU32(in, e + 4), getU32(in, e + 8), getU32(in, e + 12)};
        if (s.id < 1 || s.id > 4) return mk(UNKNOWN_SECTION, "unknown section id " + std::to_string(s.id));
        if (seen[s.id]) return mk(DUPLICATE_SECTION, "duplicate section id " + std::to_string(s.id));
        seen[s.id] = true;
        if (s.flags != 0) return mk(BAD_FLAGS, "unsupported section flags on id " + std::to_string(s.id));
        if (s.id != i + 1) return mk(BAD_SECTION_TABLE, "sections must be stored in canonical order 1,2,3,4");
        if ((u64)s.off != cur) return mk(BAD_SECTION_TABLE, "section offsets must be contiguous from 0");
        if ((u64)s.off + s.len > payload) return mk(BAD_SECTION_TABLE, "section extends past payload");
        secs[i] = s;
        cur += s.len;
    }
    for (u32 id = 1; id <= 4; id++) if (!seen[id]) return mk(MISSING_SECTION, "missing section id " + std::to_string(id));
    if (cur != payload) return mk(BAD_SECTION_TABLE, "sections do not cover payload exactly");

    size_t base = tableEnd;
    // CODE
    if (secs[0].len == 0 || secs[0].len % 8 != 0 || secs[0].len / 8 > 65536)
        return mk(BAD_CODE, "invalid code section length");
    gjisa::Module mod;
    for (size_t i = 0; i < secs[0].len / 8; i++) {
        u64 w = getU64(in, base + secs[0].off + i * 8);
        mod.code.push_back(gjisa::decode(w));
    }
    // CONST
    if (secs[1].len % 8 != 0 || secs[1].len / 8 > 65536)
        return mk(BAD_CONST, "invalid const section length");
    for (size_t i = 0; i < secs[1].len / 8; i++)
        mod.consts.push_back(getU64(in, base + secs[1].off + i * 8));
    // STRING
    Status ss = decodeStrings(in, base + secs[2].off, secs[2].len, mod.strs);
    if (!ss.ok()) return ss;
    // DEBUG
    if (secs[3].len > kMaxDebugSize) return mk(BAD_DEBUG, "debug section exceeds 1 MiB");
    std::string debug;
    debug.resize(secs[3].len);
    for (size_t i = 0; i < secs[3].len; i++) debug[i] = (char)in[base + secs[3].off + i];
    if (!validateDebugBytes(debug)) return mk(BAD_DEBUG, "debug section contains disallowed control bytes");
    Status vs = verifyDecoded(mod, mk(OK, ""));
    if (!vs.ok()) return vs;

    img.legacyV02 = false;
    img.formatMajor = fmaj; img.formatMinor = fmin; img.isaVersion = isa;
    img.minReaderMajor = rMaj; img.minReaderMinor = rMin; img.flags = flags;
    img.mod = mod;
    img.debug = debug;
    return mk(OK, "");
}

// ---------------------------------------------------------------------------
// Legacy v0.2 (GJ02) envelope and v0.2-only loader
// ---------------------------------------------------------------------------
inline Status legacyV02Encode(const gjisa::Module &mod, std::vector<u8> &out) {
    out.clear();
    std::string verr = gjisa::verifyModule(mod);
    if (!verr.empty()) return mk(VERIFY_FAILED, verr);
    if (mod.code.empty()) return mk(BAD_CODE, "empty code section");
    std::vector<u8> codeBytes(mod.code.size() * 8);
    for (size_t i = 0; i < mod.code.size(); i++) putU64(codeBytes, i * 8, gjisa::encode(mod.code[i]));
    std::vector<u8> constBytes(mod.consts.size() * 8);
    for (size_t i = 0; i < mod.consts.size(); i++) putU64(constBytes, i * 8, mod.consts[i]);
    std::vector<u8> strBytes;
    Status ss = encodeStrings(mod.strs, strBytes);
    if (!ss.ok()) return ss;
    size_t total = kLegacyHeaderSize + codeBytes.size() + constBytes.size() + strBytes.size();
    if (total > kMaxTotalSize) return mk(BAD_SIZE, "legacy GJ02 image exceeds 64 MiB limit");
    out.assign(total, 0);
    out[0] = 'G'; out[1] = 'J'; out[2] = '0'; out[3] = '2';
    putU16(out, 4, 2);
    putU16(out, 6, (u16)kLegacyHeaderSize);
    putU32(out, 8, (u32)mod.code.size());
    putU32(out, 12, (u32)mod.consts.size());
    putU32(out, 16, (u32)mod.strs.size());
    putU32(out, 20, (u32)total);
    putU32(out, 24, 0);
    putU32(out, 28, 0);
    size_t p = kLegacyHeaderSize;
    auto append = [&](const std::vector<u8> &v) {
        for (size_t i = 0; i < v.size(); i++) out[p + i] = v[i];
        p += v.size();
    };
    append(codeBytes); append(constBytes); append(strBytes);
    putU32(out, 24, crc32WithZeroField(out, 24));
    return mk(OK, "");
}

// v0.2-era loader: accepts only GJ02 version 2. A GJB1 container or any
// version > 2 is rejected with LEGACY_REJECTS_NEWER (21).
inline Status legacyV02Decode(const std::vector<u8> &in, gjisa::Module &mod) {
    mod = gjisa::Module();
    if (in.size() >= 4) {
        bool gjb = (in[0] == 'G' && in[1] == 'J' && in[2] == 'B' && in[3] == '1');
        if (gjb)
            return mk(LEGACY_REJECTS_NEWER,
                      "unsupported newer bytecode format GJB1 (v1.0); v0.2 loader accepts GJ02 version 2 only");
    }
    if (in.size() < 4) return mk(TRUNCATED, "input shorter than magic");
    if (!(in[0] == 'G' && in[1] == 'J' && in[2] == '0' && in[3] == '2'))
        return mk(BAD_MAGIC, "bad legacy magic (expected GJ02)");
    if (in.size() < kLegacyHeaderSize) return mk(TRUNCATED, "truncated GJ02 header");
    u16 ver = getU16(in, 4), hsz = getU16(in, 6);
    u32 cc = getU32(in, 8), nc = getU32(in, 12), sc = getU32(in, 16);
    u32 total = getU32(in, 20), crc = getU32(in, 24), res = getU32(in, 28);
    if (ver > 2)
        return mk(LEGACY_REJECTS_NEWER, "unsupported newer GJ02 version " + std::to_string(ver) +
                                           "; v0.2 loader accepts version 2 only");
    if (ver != 2) return mk(UNSUPPORTED_VERSION, "bad legacy version " + std::to_string(ver));
    if (hsz != kLegacyHeaderSize) return mk(BAD_HEADER, "bad legacy headerSize");
    if (res != 0) return mk(BAD_HEADER, "non-zero legacy reserved field");
    if (total > kMaxTotalSize) return mk(BAD_SIZE, "legacy totalSize exceeds 64 MiB limit");
    if (total > in.size()) return mk(TRUNCATED, "file shorter than declared legacy totalSize");
    if (total < in.size()) return mk(BAD_SIZE, "trailing bytes after declared legacy totalSize");
    if (crc32WithZeroField(in, 24) != crc) return mk(BAD_CHECKSUM, "legacy GJ02 checksum mismatch");
    if (cc == 0 || cc > 65536 || nc > 65536 || sc > 65536)
        return mk(BAD_SECTION_TABLE, "legacy pool/code count out of range");
    u64 need = (u64)kLegacyHeaderSize + (u64)cc * 8 + (u64)nc * 8;
    if (need > total) return mk(BAD_SIZE, "legacy code/const counts exceed totalSize");
    size_t p = kLegacyHeaderSize;
    for (u32 i = 0; i < cc; i++) {
        mod.code.push_back(gjisa::decode(getU64(in, p + i * 8)));
    }
    p += (size_t)cc * 8;
    for (u32 i = 0; i < nc; i++) mod.consts.push_back(getU64(in, p + i * 8));
    p += (size_t)nc * 8;
    Status ss = decodeStrings(in, p, total - p, mod.strs);
    if (!ss.ok()) return ss;
    if (mod.strs.size() != sc) return mk(BAD_STRING, "legacy string count does not match header");
    return verifyDecoded(mod, mk(OK, ""));
}

// v1.0 loader entry: accepts both GJB1 and legacy GJ02.
inline Status loadAny(const std::vector<u8> &in, GjbImage &img) {
    img = GjbImage();
    if (in.size() < 4) return mk(TRUNCATED, "input shorter than magic");
    if (in[0] == 'G' && in[1] == 'J' && in[2] == '0' && in[3] == '2') {
        gjisa::Module m;
        Status st = legacyV02Decode(in, m);
        if (!st.ok()) return st;
        img.legacyV02 = true;
        img.formatMajor = 0; img.formatMinor = 2; img.isaVersion = 2;
        img.minReaderMajor = 0; img.minReaderMinor = 2;
        img.mod = m;
        return mk(OK, "");
    }
    if (in[0] == 'G' && in[1] == 'J' && in[2] == 'B' && in[3] == '1')
        return gjbDecode(in, img);
    return mk(BAD_MAGIC, "unknown container magic (expected GJB1 or GJ02)");
}

inline Status execImage(const GjbImage &img, std::string &dec, std::string &err,
                        size_t maxSteps = 1000000) {
    dec.clear(); err.clear();
    gjisa::VM vm;
    vm.maxSteps = maxSteps;
    std::string lerr;
    if (!vm.loadVerified(img.mod, lerr)) { err = "load error: " + lerr; return mk(VERIFY_FAILED, err); }
    try {
        vm.run();
    } catch (const std::exception &ex) {
        err = std::string("run exception: ") + ex.what();
        return mk(BAD_CODE, err);
    }
    if (vm.b.empty()) { err = "VM has no b registers"; return mk(BAD_CODE, err); }
    dec = vm.b[0].toDec();
    return mk(OK, "");
}

} // namespace gjgjb

#endif // GJ_GJB_H