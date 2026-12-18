"""
FFmpeg Utility Module
Centralized ffmpeg availability detection and error handling
"""

import subprocess
import logging
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Optional, List, Dict, Any

logger = logging.getLogger("TTS.FFmpeg")

class FFmpegUtils:
    """Centralized ffmpeg utility with graceful error handling"""

    _ffmpeg_path = None
    _check_performed = False
    _path_lock = Lock()
    _path_alias = None

    @staticmethod
    def _working_executable(candidate: Optional[str]) -> Optional[str]:
        path = shutil.which(candidate) if candidate else None
        if path is None:
            return None
        path = os.path.abspath(path)
        try:
            result = subprocess.run([path, '-version'], capture_output=True, timeout=5)
            return path if result.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None

    @classmethod
    def get_path(cls, *, refresh: bool = False) -> Optional[str]:
        """Find a working system FFmpeg or the executable supplied by imageio-ffmpeg."""
        if cls._check_performed and not refresh:
            return cls._ffmpeg_path

        cls._ffmpeg_path = cls._working_executable('ffmpeg')
        if cls._ffmpeg_path is None:
            try:
                from imageio_ffmpeg import get_ffmpeg_exe

                cls._ffmpeg_path = cls._working_executable(get_ffmpeg_exe())
            except (ImportError, OSError, RuntimeError) as error:
                logger.debug("Bundled FFmpeg unavailable: %s", error)
        cls._check_performed = True
        return cls._ffmpeg_path

    @classmethod
    def is_available(cls) -> bool:
        return cls.get_path() is not None

    @classmethod
    def ensure_on_path(cls) -> bool:
        """Expose the selected binary to upstream libraries that invoke 'ffmpeg' by name."""
        with cls._path_lock:
            path = cls.get_path()
            if path is None:
                return False
            current = shutil.which('ffmpeg')
            if current is not None:
                current = Path(current).absolute()
                if current == Path(path) or (cls._path_alias and current.parent == Path(cls._path_alias.name)):
                    return True

            if cls._path_alias is None:
                directory = TemporaryDirectory(prefix="tts-suite-ffmpeg-")
                executable = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
                target = Path(directory.name) / executable
                try:
                    os.link(path, target)
                except OSError:
                    shutil.copy2(path, target)
                cls._path_alias = directory

            os.environ['PATH'] = cls._path_alias.name + os.pathsep + os.environ.get('PATH', os.defpath)
            return True

    @classmethod
    def run_command(cls, cmd_args: List[str], **kwargs) -> subprocess.CompletedProcess:
        """
        Run ffmpeg command with error handling

        Args:
            cmd_args: Command arguments (should start with input/output files)
            **kwargs: Additional subprocess.run arguments

        Returns:
            CompletedProcess result

        Raises:
            RuntimeError: If ffmpeg is not available
        """
        path = cls.get_path()
        if path is None:
            raise RuntimeError(
                "FFmpeg is unavailable. Rerun TTS Audio Suite setup to repair its dependencies."
            )

        full_cmd = [path] + cmd_args

        try:
            return subprocess.run(full_cmd, **kwargs)
        except Exception as e:
            raise RuntimeError(f"FFmpeg command failed: {e}")

    @classmethod
    def convert_to_mp3(cls, input_path: str, output_path: str,
                      bitrate: str = '320k', overwrite: bool = True) -> bool:
        """
        Convert audio file to MP3 format

        Args:
            input_path: Input audio file path
            output_path: Output MP3 file path
            bitrate: Audio bitrate (default: 320k)
            overwrite: Whether to overwrite existing files

        Returns:
            True if successful, False if ffmpeg unavailable

        Raises:
            RuntimeError: If conversion fails (but ffmpeg is available)
        """
        if not cls.is_available():
            logger.warning("⚠️ FFmpeg not available - MP3 conversion skipped")
            return False

        args = ['-i', input_path, '-b:a', bitrate]
        if overwrite:
            args.append('-y')
        args.append(output_path)

        try:
            result = cls.run_command(args, capture_output=True)
            if result.returncode != 0:
                raise RuntimeError(f"FFmpeg conversion failed: {result.stderr.decode()}")
            return True
        except Exception as e:
            logger.error(f"❌ FFmpeg MP3 conversion failed: {e}")
            raise

    @classmethod
    def get_audio_info(cls, file_path: str) -> Optional[Dict[str, Any]]:
        """
        Get audio file information using ffprobe

        Returns:
            Audio metadata, or None if ffprobe is unavailable
        """
        if not cls.is_available():
            return None

        try:
            # Use ffprobe (part of ffmpeg) to get audio info
            result = subprocess.run([
                'ffprobe', '-v', 'quiet', '-print_format', 'json',
                '-show_streams', file_path
            ], capture_output=True, text=True, timeout=10)

            if result.returncode == 0:
                import json
                data = json.loads(result.stdout)
                # Extract audio stream info
                for stream in data.get('streams', []):
                    if stream.get('codec_type') == 'audio':
                        return {
                            'duration': float(stream.get('duration', 0)),
                            'sample_rate': int(stream.get('sample_rate', 0)),
                            'channels': int(stream.get('channels', 0)),
                            'codec': stream.get('codec_name', 'unknown')
                        }
        except Exception as e:
            logger.debug(f"FFprobe failed: {e}")

        return None

    @classmethod
    def get_status_info(cls) -> Dict[str, Any]:
        """Get ffmpeg status for logging/debugging"""
        return {
            'available': cls.is_available(),
            'path': cls.get_path(),
            'checked': cls._check_performed
        }

# Global convenience functions
def is_ffmpeg_available() -> bool:
    """Check if ffmpeg is available"""
    return FFmpegUtils.is_available()

def convert_to_mp3_safe(input_path: str, output_path: str,
                       fallback_format: str = 'wav') -> tuple[str, bool]:
    """
    Safely convert to MP3 with fallback

    Returns:
        (actual_output_path, used_mp3)
    """
    if FFmpegUtils.is_available():
        try:
            FFmpegUtils.convert_to_mp3(input_path, output_path)
            return output_path, True
        except Exception as e:
            logger.warning(f"⚠️ MP3 conversion failed: {e}")

    # Fallback to original format or specified fallback
    if fallback_format == 'wav' and not output_path.endswith('.wav'):
        fallback_path = output_path.rsplit('.', 1)[0] + '.wav'
        logger.info(f"💡 Using WAV format instead of MP3: {fallback_path}")
        return fallback_path, False

    return input_path, False

def log_ffmpeg_status():
    """Log ffmpeg availability status"""
    status = FFmpegUtils.get_status_info()
    if status['available']:
        logger.info(f"✅ FFmpeg available at: {status['path']}")
    else:
        logger.warning("⚠️ FFmpeg not found - some features will use fallback formats")
        logger.info("💡 Rerun TTS Audio Suite setup to restore FFmpeg support")
