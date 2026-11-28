package dev.ujhhgtg.r8x.gradle

/** Minimal deterministic pretty-printing JSON builder with zero external runtime dependencies. */
internal class JsonWriter {
    private val sb = StringBuilder(4096)
    private var indentLevel = 0

    fun beginObject() {
        sb.append('{')
        indentLevel++
    }

    fun endObject(hadEntries: Boolean) {
        indentLevel--
        if (hadEntries) {
            newline()
        }
        sb.append('}')
    }

    fun beginArray() {
        sb.append('[')
        indentLevel++
    }

    fun endArray(hadEntries: Boolean) {
        indentLevel--
        if (hadEntries) {
            newline()
        }
        sb.append(']')
    }

    fun property(name: String, first: Boolean, writeValue: () -> Unit) {
        if (!first) {
            sb.append(',')
        }
        newline()
        writeString(name)
        sb.append(": ")
        writeValue()
    }

    fun arrayElement(first: Boolean, writeValue: () -> Unit) {
        if (!first) {
            sb.append(',')
        }
        newline()
        writeValue()
    }

    fun writeString(value: String) {
        sb.append('"')
        for (ch in value) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> {
                    if (ch.code < 0x20) {
                        sb.append(String.format("\\u%04x", ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
        }
        sb.append('"')
    }

    fun writeNullableString(value: String?) {
        if (value == null) {
            sb.append("null")
        } else {
            writeString(value)
        }
    }

    fun writeBoolean(value: Boolean) {
        sb.append(if (value) "true" else "false")
    }

    fun writeInt(value: Int) {
        sb.append(value)
    }

    fun writeStringList(items: List<String>) {
        if (items.isEmpty()) {
            sb.append("[]")
            return
        }
        beginArray()
        items.forEachIndexed { idx, item ->
            arrayElement(idx == 0) { writeString(item) }
        }
        endArray(true)
    }

    fun finish(): String {
        sb.append('\n')
        return sb.toString()
    }

    private fun newline() {
        sb.append('\n')
        repeat(indentLevel * 2) { sb.append(' ') }
    }
}
