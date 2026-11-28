package dev.ujhhgtg.r8x.gradle

import org.gradle.api.GradleException
import java.io.File
import java.io.InputStream
import java.nio.charset.StandardCharsets
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.UUID

internal data class BundledBinaryInfo(
    val platformTag: String,
    val resourcePath: String,
    val executableName: String,
    val sha256: String,
)

/**
 * Locates and extracts the bundled `r8x` native executable from the plugin classpath
 * (`dev.ujhhgtg.r8x:natives-<os>-<arch>`).
 */
internal object R8xNativeBinary {
    fun currentPlatformTag(): String? {
        val os = normalizedOs(System.getProperty("os.name").orEmpty()) ?: return null
        val arch = normalizedArch(System.getProperty("os.arch").orEmpty()) ?: return null
        return "$os-$arch"
    }

    fun executableName(osName: String = System.getProperty("os.name").orEmpty()): String =
        if (normalizedOs(osName) == "windows") "r8x.exe" else "r8x"

    fun bundledInfo(): BundledBinaryInfo? {
        val platform = currentPlatformTag() ?: return null
        val exeName = executableName()
        val resourcePath = "/dev/ujhhgtg/r8x/native/$platform/$exeName"
        val classLoader = R8xNativeBinary::class.java.classLoader
        val resourceUrl = classLoader.getResource(resourcePath.removePrefix("/")) ?: return null
        val shaPath = "$resourcePath.sha256"
        val sha256 =
            classLoader
                .getResourceAsStream(shaPath.removePrefix("/"))
                ?.use { it.readBytes().toString(StandardCharsets.UTF_8).trim() }
                ?.takeIf { it.length == 64 }
                ?: resourceUrl.openStream().use(::sha256Hex)
        return BundledBinaryInfo(
            platformTag = platform,
            resourcePath = resourcePath,
            executableName = exeName,
            sha256 = sha256,
        )
    }

    fun extractBundled(cacheRootDir: File): File {
        val info =
            bundledInfo()
                ?: throw GradleException(
                    "[r8x] No bundled native binary found on classpath for platform " +
                        "${currentPlatformTag() ?: "${System.getProperty("os.name")}/${System.getProperty("os.arch")}"}" +
                        " (pass -Pr8x.binary=/path/to/r8x to override)"
                )
        val targetDir = File(cacheRootDir, "caches/r8x/${info.platformTag}/${info.sha256}")
        val targetFile = File(targetDir, info.executableName)
        if (isReadyExecutable(targetFile)) {
            return targetFile
        }

        targetDir.mkdirs()
        val tmpFile = File(targetDir, "${info.executableName}.${UUID.randomUUID()}.tmp")
        try {
            val stream =
                R8xNativeBinary::class.java.getResourceAsStream(info.resourcePath)
                    ?: throw GradleException("[r8x] Missing classpath resource ${info.resourcePath}")
            val actualHash =
                stream.use { input ->
                    copyAndHash(input, tmpFile)
                }
            if (!actualHash.equals(info.sha256, ignoreCase = true)) {
                throw GradleException(
                    "[r8x] SHA-256 mismatch for bundled binary ${info.resourcePath}: " +
                        "expected ${info.sha256}, got $actualHash"
                )
            }
            if (!tmpFile.setExecutable(true, false)) {
                tmpFile.setExecutable(true)
            }
            try {
                Files.move(
                    tmpFile.toPath(),
                    targetFile.toPath(),
                    StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING,
                )
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(tmpFile.toPath(), targetFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
            } catch (e: Exception) {
                if (!isReadyExecutable(targetFile)) {
                    throw e
                }
            }
        } finally {
            if (tmpFile.exists()) {
                tmpFile.delete()
            }
        }
        if (!isReadyExecutable(targetFile)) {
            throw GradleException("[r8x] Failed to prepare bundled executable at ${targetFile.absolutePath}")
        }
        return targetFile
    }

    private fun isReadyExecutable(file: File): Boolean =
        file.isFile && file.length() > 0L && file.canExecute()

    private fun copyAndHash(input: InputStream, dest: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        dest.outputStream().use { out ->
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
                out.write(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun sha256Hex(input: InputStream): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(64 * 1024)
        while (true) {
            val read = input.read(buffer)
            if (read < 0) break
            digest.update(buffer, 0, read)
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    internal fun normalizedOs(name: String): String? {
        val lower = name.lowercase()
        return when {
            lower.startsWith("linux") -> "linux"
            lower.startsWith("mac") || lower.startsWith("darwin") -> "macos"
            lower.startsWith("windows") -> "windows"
            else -> null
        }
    }

    internal fun normalizedArch(name: String): String? =
        when (name.lowercase()) {
            "amd64", "x86_64", "x64" -> "x86_64"
            "aarch64", "arm64" -> "aarch64"
            else -> null
        }
}
