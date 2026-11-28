package dev.ujhhgtg.r8x.gradle

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File

class R8xNativeBinaryTest {
    @Test
    fun normalizesPlatformNames() {
        assertEquals("linux", R8xNativeBinary.normalizedOs("Linux"))
        assertEquals("macos", R8xNativeBinary.normalizedOs("Mac OS X"))
        assertEquals("windows", R8xNativeBinary.normalizedOs("Windows 11"))
        assertEquals("x86_64", R8xNativeBinary.normalizedArch("amd64"))
        assertEquals("aarch64", R8xNativeBinary.normalizedArch("arm64"))
        assertEquals("r8x", R8xNativeBinary.executableName("Linux"))
        assertEquals("r8x.exe", R8xNativeBinary.executableName("Windows 11"))
    }

    @Test
    fun extractsBundledBinaryAndExecutesHelp(@TempDir tempDir: File) {
        val info = R8xNativeBinary.bundledInfo()
        assertNotNull(info, "Expected bundled r8x binary on test runtime classpath")
        assertEquals(64, info!!.sha256.length)

        val extracted = R8xNativeBinary.extractBundled(tempDir)
        assertTrue(extracted.isFile, "Extracted binary must exist: $extracted")
        assertTrue(extracted.canExecute(), "Extracted binary must be executable: $extracted")

        // Second extraction should reuse cached file cleanly.
        val cached = R8xNativeBinary.extractBundled(tempDir)
        assertEquals(extracted.canonicalFile, cached.canonicalFile)

        // Verify the extracted native executable actually runs.
        val proc = ProcessBuilder(extracted.absolutePath, "--help").redirectErrorStream(true).start()
        val output = proc.inputStream.bufferedReader().readText()
        val rc = proc.waitFor()
        assertEquals(0, rc, "Expected r8x --help exit code 0, got $rc:\n$output")
        assertTrue(output.contains("--request"), "Expected --request in r8x --help output:\n$output")
    }
}
