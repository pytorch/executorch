/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <executorch/examples/models/muse-glimmer/runtime/engine/muse_glimmer_video_sampling.h>

#import <AVFoundation/AVFoundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unistd.h>

namespace executorch::extension::llm {
namespace {
using video::Rotation;
using runtime::Error;

struct TemporaryVideo {
  explicit TemporaryVideo(const std::vector<uint8_t>& bytes) {
    path = std::string(NSTemporaryDirectory().fileSystemRepresentation) +
        "/glimmer-video-XXXXXX.mp4";
    int fd = mkstemps(path.data(), 4);
    if (fd < 0) {
      path.clear();
      return;
    }
    size_t offset = 0;
    while (offset < bytes.size()) {
      ssize_t written = write(fd, bytes.data() + offset, bytes.size() - offset);
      if (written <= 0) {
        break;
      }
      offset += static_cast<size_t>(written);
    }
    valid = close(fd) == 0 && offset == bytes.size();
  }

  ~TemporaryVideo() {
    if (!path.empty()) {
      unlink(path.c_str());
    }
  }
  std::string path;
  bool valid = false;
};

AVAssetReaderTrackOutput* open_track(
    AVAssetReader* reader,
    AVAssetTrack* track,
    NSDictionary* settings) {
  if (!reader) {
    return nil;
  }
  auto* output =
      [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:settings];
  output.alwaysCopiesSampleData = NO;
  if (![reader canAddOutput:output]) {
    return nil;
  }
  [reader addOutput:output];
  return [reader startReading] ? output : nil;
}

bool has_duration(CMTime time) {
  return CMTIME_IS_NUMERIC(time) && time.value > 0;
}

bool hidden_sample(CFArrayRef attachments, CMItemCount index) {
  if (!attachments || index >= CFArrayGetCount(attachments)) {
    return false;
  }
  const auto flags =
      static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(attachments, index));
  return CFDictionaryGetValue(flags, kCMSampleAttachmentKey_DoNotDisplay) ==
      kCFBooleanTrue;
}

MuseGlimmerRGBImage read_rgb(CVPixelBufferRef pixels, Rotation rotation) {
  const int source_w = static_cast<int>(CVPixelBufferGetWidth(pixels));
  const int source_h = static_cast<int>(CVPixelBufferGetHeight(pixels));
  // CoreVideo expresses the clean aperture from the lower-left corner. Use
  // the encoded aperture before applying the track's orientation and resize.
  const CGRect clean = CVImageBufferGetCleanRect(pixels);
  const double right = clean.origin.x + clean.size.width;
  const double top = clean.origin.y + clean.size.height;
  if (!std::isfinite(right) || !std::isfinite(top) ||
      !std::isfinite(clean.origin.x) || !std::isfinite(clean.origin.y) ||
      clean.origin.x < 0 || clean.origin.y < 0 ||
      right > source_w || top > source_h ||
      clean.size.width <= 0 || clean.size.height <= 0) {
    return {};
  }
  const int left = static_cast<int>(std::lround(clean.origin.x));
  const int upper = source_h - static_cast<int>(std::lround(top));
  const int clean_w = static_cast<int>(std::lround(right)) - left;
  const int clean_h = source_h -
      static_cast<int>(std::lround(clean.origin.y)) - upper;
  if (clean_w <= 0 || clean_h <= 0) {
    return {};
  }
  const int width = rotation.a ? clean_w : clean_h;
  const int height = rotation.d ? clean_h : clean_w;
  if (CVPixelBufferLockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly) !=
      kCVReturnSuccess) {
    return {};
  }
  const auto* data = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddress(pixels));
  const auto stride = CVPixelBufferGetBytesPerRow(pixels);
  if (!data || stride < static_cast<size_t>(source_w) * 4) {
    CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
    return {};
  }
  auto rgb = video::orient_rgb(
      video::PixelFormat::BGRA,
      data + static_cast<size_t>(upper) * stride + 4 * left,
      stride, clean_w, clean_h, rotation, width, height);
  CVPixelBufferUnlockBaseAddress(pixels, kCVPixelBufferLock_ReadOnly);
  return {std::move(rgb), width, height};
}
} // namespace

bool muse_glimmer_video_available() {
  return true;
}

runtime::Result<std::vector<MuseGlimmerVideoPair>> decode_muse_glimmer_video(
    const std::vector<uint8_t>& bytes,
    MuseGlimmerImageLimits& limits,
    int64_t max_tokens_per_pair,
    int64_t max_source_frame_pixels,
    const std::function<bool()>& cancelled,
    MuseGlimmerVideoPixelRequirement* requirement) {
  @autoreleasepool {
    if (bytes.size() < 12 || bytes.size() > limits.max_encoded_bytes ||
        std::memcmp(bytes.data() + 4, "ftyp", 4) != 0 || cancelled()) {
      return Error::InvalidExternalData;
    }
    TemporaryVideo file(bytes);
    if (!file.valid) {
      return Error::AccessFailed;
    }
    auto* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file.path.c_str()]];
    auto* asset = [AVURLAsset URLAssetWithURL:url options:@{
      AVURLAssetPreferPreciseDurationAndTimingKey : @YES,
      AVURLAssetReferenceRestrictionsKey : @(AVAssetReferenceRestrictionForbidAll)
    }];
    auto* track = [asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
    if (!track) {
      return Error::InvalidExternalData;
    }
    const auto natural = track.naturalSize;
    const auto transform = track.preferredTransform;
    if (!std::isfinite(natural.width) || !std::isfinite(natural.height) ||
        natural.width < 1 || natural.height < 1 ||
        natural.width > limits.max_image_dimension ||
        natural.height > limits.max_image_dimension ||
        natural.width * natural.height > max_source_frame_pixels) {
      return Error::OutOfResources;
    }
    if (!std::isfinite(transform.a) || !std::isfinite(transform.b) ||
        !std::isfinite(transform.c) || !std::isfinite(transform.d) ||
        std::abs(transform.a) > 1 || std::abs(transform.b) > 1 ||
        std::abs(transform.c) > 1 || std::abs(transform.d) > 1) {
      return Error::InvalidExternalData;
    }
    const Rotation rotation{
        static_cast<int>(std::lround(transform.a)),
        static_cast<int>(std::lround(transform.b)),
        static_cast<int>(std::lround(transform.c)),
        static_cast<int>(std::lround(transform.d))};
    if (!rotation.valid()) {
      return Error::InvalidExternalData;
    }
    const int width = rotation.a ? natural.width : natural.height;
    const int height = rotation.d ? natural.height : natural.width;
    const int64_t source_frames = video::source_frame_limit(width, height);

    auto* segments = track.segments;
    if (segments.count > video::kMaxSourceFrames) {
      return Error::OutOfResources;
    }
    std::vector<CMTimeRange> empty_edits;
    CMTime visible_duration = kCMTimeZero;
    for (AVAssetTrackSegment* segment in segments) {
      const auto interval = segment.timeMapping.target;
      if (!CMTIME_IS_NUMERIC(interval.start) || !has_duration(interval.duration)) {
        continue;
      }
      if (segment.empty) {
        empty_edits.push_back(interval);
      } else {
        visible_duration = CMTimeAdd(visible_duration, interval.duration);
      }
    }
    std::sort(empty_edits.begin(), empty_edits.end(), [](auto left, auto right) {
      return CMTimeCompare(left.start, right.start) < 0;
    });
    const auto is_empty_edit = [&](CMTime pts) {
      if (!CMTIME_IS_NUMERIC(pts)) {
        return false;
      }
      // Track segments partition the presentation timeline.
      const auto next = std::upper_bound(
          empty_edits.begin(), empty_edits.end(), pts,
          [](CMTime time, const CMTimeRange& gap) {
            return CMTimeCompare(time, gap.start) < 0;
          });
      return next != empty_edits.begin() &&
          CMTimeRangeContainsTime(*(next - 1), pts);
    };
    if (!has_duration(visible_duration)) {
      visible_duration = track.timeRange.duration;
    }
    auto* counter = [[AVAssetReader alloc] initWithAsset:asset error:nil];
    auto* compressed = open_track(counter, track, nil);
    if (!compressed) {
      return Error::InvalidExternalData;
    }
    int64_t scanned = 0;
    int64_t frame_count = 0;
    CMTime media_duration = kCMTimeZero;
    bool complete_durations = true;
    while (auto sample = [compressed copyNextSampleBuffer]) {
      const auto count = CMSampleBufferGetNumSamples(sample);
      const bool interrupted = cancelled();
      // Timeline markers have no samples. Charge them to the scan limit
      // without including them in the visible frame count.
      const int64_t charge = std::max<int64_t>(1, count);
      if (interrupted || count < 0 || charge > source_frames - scanned) {
        CFRelease(sample);
        [counter cancelReading];
        return interrupted || count < 0 ? Error::InvalidArgument
                                        : Error::OutOfResources;
      }
      scanned += charge;
      const auto attachments =
          CMSampleBufferGetSampleAttachmentsArray(sample, false);
      // Compressed timestamps are in media time. Empty edit ranges are in
      // the presentation timeline and only apply to the decoded pass.
      for (CMItemCount i = 0; i < count; ++i) {
        if (hidden_sample(attachments, i)) {
          continue;
        }
        ++frame_count;
        CMSampleTimingInfo timing;
        if (CMSampleBufferGetSampleTimingInfo(sample, i, &timing) == noErr &&
            has_duration(timing.duration)) {
          media_duration = CMTimeAdd(media_duration, timing.duration);
        } else {
          complete_durations = false;
        }
      }
      CFRelease(sample);
    }
    if (counter.status != AVAssetReaderStatusCompleted) {
      return Error::InvalidExternalData;
    }
    // Sum in the media timescale before converting to seconds. A trim can
    // cut through the last sample. Allow a single edit-timescale tick of
    // rounding before using the shorter visible duration.
    if (!complete_durations || !has_duration(media_duration) ||
        (has_duration(visible_duration) &&
         CMTimeCompare(
             CMTimeSubtract(media_duration, visible_duration),
             CMTimeMake(1, visible_duration.timescale)) > 0)) {
      media_duration = visible_duration;
    }
    auto* reader = [[AVAssetReader alloc] initWithAsset:asset error:nil];
    auto* output = open_track(reader, track, @{
      (NSString*)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)
    });
    if (!output) {
      return Error::InvalidExternalData;
    }
    int64_t decoded_pixels = 0;
    int64_t decoded_buffers = 0;
    auto result = video::sample_pairs(
        width,
        height,
        frame_count,
        CMTimeGetSeconds(media_duration),
        max_tokens_per_pair,
        bytes.size(),
        limits,
        cancelled,
        [&](bool take, MuseGlimmerRGBImage& rgb) {
          while (auto sample = [output copyNextSampleBuffer]) {
            const bool interrupted = cancelled();
            if (interrupted || ++decoded_buffers > video::kMaxSourceFrames) {
              CFRelease(sample);
              return interrupted ? Error::InvalidExternalData
                                 : Error::OutOfResources;
            }
            const bool skip = CMSampleBufferGetNumSamples(sample) == 0 ||
                hidden_sample(
                    CMSampleBufferGetSampleAttachmentsArray(sample, false), 0) ||
                is_empty_edit(CMSampleBufferGetPresentationTimeStamp(sample));
            auto pixels = CMSampleBufferGetImageBuffer(sample);
            if (pixels) {
              const auto w = CVPixelBufferGetWidth(pixels);
              const auto h = CVPixelBufferGetHeight(pixels);
              if (w == 0 || h == 0 || w > limits.max_image_dimension ||
                  h > limits.max_image_dimension) {
                CFRelease(sample);
                return Error::InvalidExternalData;
              }
              const int64_t source_pixels = static_cast<int64_t>(w) * h;
              if (source_pixels > max_source_frame_pixels ||
                  source_pixels > video::kMaxSourceDecodePixels - decoded_pixels) {
                CFRelease(sample);
                return Error::OutOfResources;
              }
              decoded_pixels += source_pixels;
              if (!skip && take) {
                rgb = read_rgb(pixels, rotation);
              }
            } else if (!skip) {
              CFRelease(sample);
              return Error::InvalidExternalData;
            }
            CFRelease(sample);
            if (!skip) {
              return Error::Ok;
            }
          }
          return Error::InvalidExternalData;
        },
        requirement);
    [reader cancelReading];
    return result;
  }
}
} // namespace executorch::extension::llm
