// `cargo xtask codegen` が生成した。手で書き換えない。
// 元は xtask/src/ops/ の操作の宣言。

use crate::syntax::{Form, OpOption, Param, Setting, Slot, Ty};

/// convert の操作のオプション。Pipeline に載る操作を、リファレンスの順に並べる。
pub(crate) static OPS: &[OpOption] = &[
    OpOption {
        op: "crop",
        long: "crop",
        form: Form::Value,
        params: &[
            Param {
                name: "x",
                ty: Ty::UInt(u32::MAX as u64, None),
                required: true,
                null: false,
            },
            Param {
                name: "y",
                ty: Ty::UInt(u32::MAX as u64, None),
                required: true,
                null: false,
            },
            Param {
                name: "width",
                ty: Ty::UInt(u32::MAX as u64, None),
                required: true,
                null: false,
            },
            Param {
                name: "height",
                ty: Ty::UInt(u32::MAX as u64, None),
                required: true,
                null: false,
            },
        ],
        slots: &[Slot::One(0), Slot::One(1), Slot::One(2), Slot::One(3)],
        value_name: "X,Y,WIDTH,HEIGHT",
        help: "Crop a rectangle",
        long_help: "Crop a rectangle. The result is a view that shares the source buffer; no\npixels are copied. An empty rectangle or one that reaches outside the image\nis an error.\n\nThe value is items separated by commas, in this order, or name=value:\n  x: integer; required. Left edge. Unit: pixels.\n  y: integer; required. Top edge. Unit: pixels.\n  width: integer; required. Width. Unit: pixels.\n  height: integer; required. Height. Unit: pixels.\n\nExample: --crop 100,80,640,360",
    },
    OpOption {
        op: "pad",
        long: "pad",
        form: Form::Value,
        params: &[
            Param {
                name: "left",
                ty: Ty::UInt(u32::MAX as u64, None),
                required: false,
                null: false,
            },
            Param {
                name: "top",
                ty: Ty::UInt(u32::MAX as u64, None),
                required: false,
                null: false,
            },
            Param {
                name: "right",
                ty: Ty::UInt(u32::MAX as u64, None),
                required: false,
                null: false,
            },
            Param {
                name: "bottom",
                ty: Ty::UInt(u32::MAX as u64, None),
                required: false,
                null: false,
            },
            Param {
                name: "mode",
                ty: Ty::Enum(&["constant", "edge", "reflect"]),
                required: false,
                null: false,
            },
            Param {
                name: "fill",
                ty: Ty::F64List,
                required: false,
                null: false,
            },
        ],
        slots: &[
            Slot::One(0),
            Slot::One(1),
            Slot::One(2),
            Slot::One(3),
            Slot::One(4),
            Slot::One(5),
        ],
        value_name: "LEFT,TOP,RIGHT,BOTTOM,MODE,FILL...",
        help: "Add borders",
        long_help: "Add borders. mode chooses how to fill them: a constant color, the edge\npixels, or a reflection. Without any border the input is returned as is.\n\nThe value is items separated by commas, in this order, or name=value:\n  left: integer; default: 0. Pixels to add on the left. Unit: pixels.\n  top: integer; default: 0. Pixels to add at the top. Unit: pixels.\n  right: integer; default: 0. Pixels to add on the right. Unit: pixels.\n  bottom: integer; default: 0. Pixels to add at the bottom. Unit: pixels.\n  mode: constant, edge or reflect; default: constant. How to fill the\n    border.\n  fill: numbers; default: 0. Border color for constant; the default is\n    opaque black. One value sets every color channel and makes alpha opaque;\n    otherwise give one value per channel in memory order (B, G, R for BGR).\n    Ignored by the other modes. Unit: normalized (0 to 1).\n\nExample: --pad 8,8,8,8,edge",
    },
    OpOption {
        op: "flip_vertical",
        long: "flip-vertical",
        form: Form::Bare,
        params: &[],
        slots: &[],
        value_name: "",
        help: "Flip upside down",
        long_help: "Flip upside down.\n\nExample: --flip-vertical",
    },
    OpOption {
        op: "flip_horizontal",
        long: "flip-horizontal",
        form: Form::Bare,
        params: &[],
        slots: &[],
        value_name: "",
        help: "Flip left to right",
        long_help: "Flip left to right.\n\nExample: --flip-horizontal",
    },
    OpOption {
        op: "rotate90",
        long: "rotate90",
        form: Form::Value,
        params: &[Param {
            name: "turns",
            ty: Ty::Int(i32::MIN as i64, i32::MAX as i64, None),
            required: false,
            null: false,
        }],
        slots: &[Slot::One(0)],
        value_name: "TURNS",
        help: "Rotate by a multiple of 90 degrees",
        long_help: "Rotate by a multiple of 90 degrees. Positive turns are clockwise, negative\nones counterclockwise; only the remainder of 4 matters.\n\nThe value is items separated by commas, in this order, or name=value:\n  turns: integer; default: 1. Number of quarter turns clockwise. Unit:\n    quarter turns clockwise.\n\nExample: --rotate90 3",
    },
    OpOption {
        op: "resize",
        long: "resize",
        form: Form::Value,
        params: &[
            Param {
                name: "width",
                ty: Ty::UInt(u32::MAX as u64, Some((1, 4294967295))),
                required: false,
                null: false,
            },
            Param {
                name: "height",
                ty: Ty::UInt(u32::MAX as u64, Some((1, 4294967295))),
                required: false,
                null: false,
            },
            Param {
                name: "fit",
                ty: Ty::Enum(&["stretch", "contain", "cover"]),
                required: false,
                null: false,
            },
            Param {
                name: "filter",
                ty: Ty::Enum(&[
                    "nearest", "box", "bilinear", "bicubic", "mitchell", "lanczos3",
                ]),
                required: false,
                null: false,
            },
            Param {
                name: "linear",
                ty: Ty::Bool,
                required: false,
                null: false,
            },
        ],
        slots: &[
            Slot::Joined(&[0, 1], 'x'),
            Slot::One(2),
            Slot::One(3),
            Slot::One(4),
        ],
        value_name: "WIDTHxHEIGHT,FIT,FILTER,LINEAR",
        help: "Scale up or down",
        long_help: "Scale up or down. With only width or only height, the other side keeps the\naspect ratio; with both, fit decides. At least one of them is required, and\n0 is an error. Images with straight alpha are resampled with color weighted\nby alpha.\n\nThe value is items separated by commas, in this order, or name=value:\n  width: integer; default: decided from height, keeping the aspect ratio.\n    Output width. Unit: pixels. Range: ≥ 1.\n  height: integer; default: decided from width, keeping the aspect ratio.\n    Output height. Unit: pixels. Range: ≥ 1.\n  fit: stretch, contain or cover; default: stretch. How to fit when both\n    width and height are given.\n  filter: nearest, box, bilinear, bicubic, mitchell or lanczos3; default:\n    lanczos3. Resampling filter.\n  linear: true or false; default: false. Convert sRGB values to linear light\n    before resampling and back afterwards.\nwidth and height go in one item, WIDTHxHEIGHT; a part can be left empty.\n\nExample: --resize 320x",
    },
    OpOption {
        op: "gray",
        long: "gray",
        form: Form::Flag,
        params: &[Param {
            name: "weights",
            ty: Ty::Enum(&["bt601", "bt709", "average"]),
            required: false,
            null: false,
        }],
        slots: &[Slot::One(0)],
        value_name: "WEIGHTS",
        help: "Convert to gray",
        long_help: "Convert to gray. Alpha is kept (the result is GrayA); a gray input is\nreturned as is.\n\nWithout a value every parameter takes its default. The value goes after = as items separated by commas, in this order, or as name=value:\n  weights: bt601, bt709 or average; default: bt601. Weights of R, G and B.\n\nExample: --gray=bt709",
    },
    OpOption {
        op: "to",
        long: "to",
        form: Form::Value,
        params: &[Param {
            name: "layout",
            ty: Ty::Enum(&["gray", "graya", "rgb", "rgba", "bgr", "bgra"]),
            required: true,
            null: false,
        }],
        slots: &[Slot::One(0)],
        value_name: "LAYOUT",
        help: "Convert the channel layout: swap RGB and BGR, add alpha (opaque) or drop it, and convert between gray (BT.601) and color",
        long_help: "Convert the channel layout: swap RGB and BGR, add alpha (opaque) or drop it,\nand convert between gray (BT.601) and color. The same layout is returned as\nis.\n\nThe value is items separated by commas, in this order, or name=value:\n  layout: gray, graya, rgb, rgba, bgr or bgra; required. Target layout.\n\nExample: --to bgra",
    },
    OpOption {
        op: "premultiply",
        long: "premultiply",
        form: Form::Bare,
        params: &[],
        slots: &[],
        value_name: "",
        help: "Multiply color by alpha (premultiplied alpha)",
        long_help: "Multiply color by alpha (premultiplied alpha). Images without alpha and\nimages that are already premultiplied are returned as is.\n\nExample: --premultiply",
    },
    OpOption {
        op: "unpremultiply",
        long: "unpremultiply",
        form: Form::Bare,
        params: &[],
        slots: &[],
        value_name: "",
        help: "Divide premultiplied color by alpha (straight alpha); color becomes 0 where alpha is 0",
        long_help: "Divide premultiplied color by alpha (straight alpha); color becomes 0 where\nalpha is 0. Images without alpha and images that are not premultiplied are\nreturned as is.\n\nExample: --unpremultiply",
    },
    OpOption {
        op: "depth",
        long: "depth",
        form: Form::Value,
        params: &[Param {
            name: "type",
            ty: Ty::Enum(&["u8", "u16", "f32"]),
            required: true,
            null: false,
        }],
        slots: &[Slot::One(0)],
        value_name: "TYPE",
        help: "Convert the sample type",
        long_help: "Convert the sample type. u8 to u16 is v × 257, u16 to u8 is round(v / 257),\nintegers to f32 divide by the maximum, and f32 to integers clamp to 0–1 and\nround half up.\n\nThe value is items separated by commas, in this order, or name=value:\n  type: u8, u16 or f32; required. Target sample type.\n\nExample: --depth f32",
    },
    OpOption {
        op: "channel",
        long: "channel",
        form: Form::Value,
        params: &[Param {
            name: "i",
            ty: Ty::UInt(usize::MAX as u64, None),
            required: true,
            null: false,
        }],
        slots: &[Slot::One(0)],
        value_name: "I",
        help: "Extract one channel as a gray image",
        long_help: "Extract one channel as a gray image. The index is in memory order (0 is blue\nfor BGR).\n\nThe value is items separated by commas, in this order, or name=value:\n  i: integer; required. Channel index in memory order.\n\nExample: --channel 3",
    },
    OpOption {
        op: "levels",
        long: "levels",
        form: Form::Value,
        params: &[
            Param {
                name: "black",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "white",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "gamma",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "out_black",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "out_white",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "channels",
                ty: Ty::Channels,
                required: false,
                null: false,
            },
        ],
        slots: &[
            Slot::One(0),
            Slot::One(1),
            Slot::One(2),
            Slot::One(3),
            Slot::One(4),
            Slot::One(5),
        ],
        value_name: "BLACK,WHITE,GAMMA,OUT_BLACK,OUT_WHITE,CHANNELS",
        help: "Levels (ImageMagick's -level with an output range)",
        long_help: "Levels (ImageMagick's -level with an output range). With t = clamp((v -\nblack) / (white - black), 0, 1) and s = t^(1/gamma), the result is out_black\n× (1 - s) + out_white × s. white must be greater than black and gamma must\nbe positive.\n\nThe value is items separated by commas, in this order, or name=value:\n  black: number; default: 0. Input black point; values at or below it become\n    out_black. Unit: normalized (0 to 1).\n  white: number; default: 1. Input white point; values at or above it become\n    out_white. Unit: normalized (0 to 1).\n  gamma: number; default: 1. Gamma; above 1 brightens the midtones. Range: >\n    0.\n  out_black: number; default: 0. Output black point. Unit: normalized (0 to\n    1).\n  out_white: number; default: 1. Output white point. It may be below\n    out_black (the result is inverted). Unit: normalized (0 to 1).\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --levels 0.1,0.9,1.2",
    },
    OpOption {
        op: "gamma",
        long: "gamma",
        form: Form::Value,
        params: &[
            Param {
                name: "g",
                ty: Ty::F64,
                required: true,
                null: false,
            },
            Param {
                name: "channels",
                ty: Ty::Channels,
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0), Slot::One(1)],
        value_name: "G,CHANNELS",
        help: "Gamma correction, v' = v^(1/g)",
        long_help: "Gamma correction, v' = v^(1/g). Setting g above 1 brightens the midtones.\nFor f32 images, this formula also applies to inputs above 1 without\nclamping. Negative inputs keep their sign with v' = -(-v)^(1/g).\n\nThe value is items separated by commas, in this order, or name=value:\n  g: number; required. Gamma. Range: > 0.\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --gamma 2.2",
    },
    OpOption {
        op: "brightness_contrast",
        long: "brightness-contrast",
        form: Form::Value,
        params: &[
            Param {
                name: "brightness",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "contrast",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "channels",
                ty: Ty::Channels,
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0), Slot::One(1), Slot::One(2)],
        value_name: "BRIGHTNESS,CONTRAST,CHANNELS",
        help: "Brightness and contrast with the formula of ImageMagick 7.1.2-36's -brightness-contrast (BrightnessContrastImage; the arguments are its percentages divided by 100)",
        long_help: "Brightness and contrast with the formula of ImageMagick 7.1.2-36's\n-brightness-contrast (BrightnessContrastImage; the arguments are its\npercentages divided by 100). The slope is 1 + contrast for a negative\ncontrast and 1 / (1 - contrast) otherwise (1e14 at 1), and v' = slope × (v -\n0.5 + brightness) + 0.5, so the slope also scales the brightness. With\ncontrast 0, brightness is simply added. Integer images are rounded to the\nnearest value (halves up) and clamped to their range; f32 images are not\nclamped.\n\nThe value is items separated by commas, in this order, or name=value:\n  brightness: number; default: 0. Brightness. Range: -1 to 1.\n  contrast: number; default: 0. Contrast. Range: -1 to 1.\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --brightness-contrast 0.1,0.2",
    },
    OpOption {
        op: "curves",
        long: "curves",
        form: Form::Value,
        params: &[
            Param {
                name: "points",
                ty: Ty::Points,
                required: true,
                null: false,
            },
            Param {
                name: "channels",
                ty: Ty::Channels,
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0)],
        value_name: "X:Y...",
        help: "Tone curve through the given points (monotone cubic interpolation, Fritsch-Carlson)",
        long_help: "Tone curve through the given points (monotone cubic interpolation,\nFritsch-Carlson). Points are sorted by x; at least 2 are needed and x must\nnot repeat. Left of the first point and right of the last, the curve stays\nflat.\n\nThe value is items separated by commas, in this order, or name=value:\n  points: points x:y; required. Control points (x, y). Unit: normalized (0\n    to 1).\n  channels: channels; default: color. By name only. Channels to change:\n    \"color\" (the color channels; alpha is left as is), \"all\", \"alpha\",\n    \"gray\", letters from r, g, b, a and y (\"r\" is red for both RGB and BGR),\n    or a bit mask of channel indices in memory order.\n\nExample: --curves 0:0,0.5:0.6,1:1",
    },
    OpOption {
        op: "auto_level",
        long: "auto-level",
        form: Form::Flag,
        params: &[Param {
            name: "channels",
            ty: Ty::Channels,
            required: false,
            null: false,
        }],
        slots: &[Slot::One(0)],
        value_name: "CHANNELS",
        help: "Stretch the minimum and maximum of the chosen channels (taken together) to 0 and 1, keeping the balance between channels",
        long_help: "Stretch the minimum and maximum of the chosen channels (taken together) to 0\nand 1, keeping the balance between channels. A uniform image is returned as\nis.\n\nWithout a value every parameter takes its default. The value goes after = as items separated by commas, in this order, or as name=value:\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --auto-level",
    },
    OpOption {
        op: "contrast_stretch",
        long: "contrast-stretch",
        form: Form::Value,
        params: &[
            Param {
                name: "black",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "white",
                ty: Ty::F64,
                required: false,
                null: false,
            },
            Param {
                name: "channels",
                ty: Ty::Channels,
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0), Slot::One(1), Slot::One(2)],
        value_name: "BLACK,WHITE,CHANNELS",
        help: "Stretch contrast like ImageMagick's -contrast-stretch: the given fractions of the darkest and the brightest pixels are saturated, and the rest is stretched to 0 to 1",
        long_help: "Stretch contrast like ImageMagick's -contrast-stretch: the given fractions\nof the darkest and the brightest pixels are saturated, and the rest is\nstretched to 0 to 1. black + white must be below 1.\n\nThe value is items separated by commas, in this order, or name=value:\n  black: number; default: 0. Fraction of pixels saturated to black. Unit:\n    fraction of pixels. Range: ≥ 0.\n  white: number; default: 0. Fraction of pixels saturated to white. Unit:\n    fraction of pixels. Range: ≥ 0.\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --contrast-stretch 0.01,0.01",
    },
    OpOption {
        op: "normalize",
        long: "normalize",
        form: Form::Flag,
        params: &[Param {
            name: "channels",
            ty: Ty::Channels,
            required: false,
            null: false,
        }],
        slots: &[Slot::One(0)],
        value_name: "CHANNELS",
        help: "contrast_stretch with black = 0.02 and white = 0.01, as ImageMagick's -normalize",
        long_help: "contrast_stretch with black = 0.02 and white = 0.01, as ImageMagick's\n-normalize. These fractions are part of pipeline version 1.\n\nWithout a value every parameter takes its default. The value goes after = as items separated by commas, in this order, or as name=value:\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --normalize",
    },
    OpOption {
        op: "invert",
        long: "invert",
        form: Form::Flag,
        params: &[Param {
            name: "channels",
            ty: Ty::Channels,
            required: false,
            null: false,
        }],
        slots: &[Slot::One(0)],
        value_name: "CHANNELS",
        help: "Invert, v' = 1 - v (maximum - v for integer samples)",
        long_help: "Invert, v' = 1 - v (maximum - v for integer samples).\n\nWithout a value every parameter takes its default. The value goes after = as items separated by commas, in this order, or as name=value:\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --invert",
    },
    OpOption {
        op: "threshold",
        long: "threshold",
        form: Form::Value,
        params: &[
            Param {
                name: "value",
                ty: Ty::F64,
                required: true,
                null: false,
            },
            Param {
                name: "channels",
                ty: Ty::Channels,
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0), Slot::One(1)],
        value_name: "VALUE,CHANNELS",
        help: "Binarize: values above value become the maximum (1 for f32), the others 0",
        long_help: "Binarize: values above value become the maximum (1 for f32), the others 0.\n\nThe value is items separated by commas, in this order, or name=value:\n  value: number; required. Threshold. Unit: normalized (0 to 1).\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --threshold 0.5",
    },
    OpOption {
        op: "posterize",
        long: "posterize",
        form: Form::Value,
        params: &[
            Param {
                name: "levels",
                ty: Ty::UInt(u32::MAX as u64, Some((2, 4294967295))),
                required: true,
                null: false,
            },
            Param {
                name: "channels",
                ty: Ty::Channels,
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0), Slot::One(1)],
        value_name: "LEVELS,CHANNELS",
        help: "Reduce each channel to levels steps",
        long_help: "Reduce each channel to levels steps. With L = levels, the result is round(v\n× (L - 1)) / (L - 1). For f32 images, clamp v to the range 0 to 1 first.\n\nThe value is items separated by commas, in this order, or name=value:\n  levels: integer; required. Number of steps. Range: ≥ 2.\n  channels: channels; default: color. Channels to change: \"color\" (the color\n    channels; alpha is left as is), \"all\", \"alpha\", \"gray\", letters from r,\n    g, b, a and y (\"r\" is red for both RGB and BGR), or a bit mask of\n    channel indices in memory order.\n\nExample: --posterize 4",
    },
    OpOption {
        op: "lut",
        long: "lut",
        form: Form::Value,
        params: &[
            Param {
                name: "table",
                ty: Ty::F64List,
                required: true,
                null: false,
            },
            Param {
                name: "channels",
                ty: Ty::Channels,
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0)],
        value_name: "TABLE...",
        help: "Apply a lookup table sampled evenly over 0 to 1 (at least 2 entries, linear interpolation in between)",
        long_help: "Apply a lookup table sampled evenly over 0 to 1 (at least 2 entries, linear\ninterpolation in between). Inputs below 0 or above 1 take the end values.\nOne table is shared by all chosen channels.\n\nThe value is items separated by commas, in this order, or name=value:\n  table: numbers; required. Output values. Unit: normalized (0 to 1).\n  channels: channels; default: color. By name only. Channels to change:\n    \"color\" (the color channels; alpha is left as is), \"all\", \"alpha\",\n    \"gray\", letters from r, g, b, a and y (\"r\" is red for both RGB and BGR),\n    or a bit mask of channel indices in memory order.\n\nExample: --lut 0,0.2,1",
    },
    OpOption {
        op: "draw_rect",
        long: "draw-rect",
        form: Form::Value,
        params: &[
            Param {
                name: "rect",
                ty: Ty::Rect,
                required: true,
                null: false,
            },
            Param {
                name: "color",
                ty: Ty::F64List,
                required: true,
                null: false,
            },
            Param {
                name: "thickness",
                ty: Ty::UInt(u32::MAX as u64, Some((1, 4294967295))),
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0), Slot::One(1)],
        value_name: "X,Y,WIDTH,HEIGHT,COLOR...",
        help: "Draw the outline of a rectangle, thickness pixels wide inside the rectangle (a thickness of half the width or height or more fills it)",
        long_help: "Draw the outline of a rectangle, thickness pixels wide inside the rectangle\n(a thickness of half the width or height or more fills it). Parts outside\nthe image are cut off; pixels are replaced, not blended.\n\nThe value is items separated by commas, in this order, or name=value:\n  rect: x,y,width,height; required. Rectangle to draw. An empty one is an\n    error.\n  color: numbers; required. Color, with the rules of fill of pad. Values are\n    written as they are, so give premultiplied values to a premultiplied\n    image. Unit: normalized (0 to 1).\n  thickness: integer; default: 1. By name only. Line width. Unit: pixels.\n    Range: ≥ 1.\n\nExample: --draw-rect 10,10,50,30,1,0,0,thickness=2",
    },
    OpOption {
        op: "draw_circle",
        long: "draw-circle",
        form: Form::Value,
        params: &[
            Param {
                name: "center",
                ty: Ty::PixelPoint,
                required: true,
                null: false,
            },
            Param {
                name: "radius",
                ty: Ty::UInt(u32::MAX as u64, Some((1, 4294967295))),
                required: true,
                null: false,
            },
            Param {
                name: "color",
                ty: Ty::F64List,
                required: true,
                null: false,
            },
            Param {
                name: "thickness",
                ty: Ty::UInt(u32::MAX as u64, Some((1, 4294967295))),
                required: false,
                null: false,
            },
        ],
        slots: &[Slot::One(0), Slot::One(1), Slot::One(2)],
        value_name: "X,Y,RADIUS,COLOR...",
        help: "Draw a circle with its outline inside the radius",
        long_help: "Draw a circle with its outline inside the radius. Replace pixels at\ndistances greater than radius minus thickness and at most radius from the\ncenter. A thickness of at least the radius fills the disk. Clip at the image\nedges without moving the center.\n\nThe value is items separated by commas, in this order, or name=value:\n  center: x,y; required. Nonnegative pixel coordinates (x, y), such as a\n    match's center_pixel.\n  radius: integer; required. Outer radius. Unit: pixels. Range: ≥ 1.\n  color: numbers; required. Color, with the rules of fill of pad. Values are\n    written as they are, so give premultiplied values to a premultiplied\n    image. Unit: normalized (0 to 1).\n  thickness: integer; default: 1. By name only. Line width. Unit: pixels.\n    Range: ≥ 1.\n\nExample: --draw-circle 30,20,12,1,0,0,thickness=3",
    },
];

/// find の設定のオプション。`find_all` の宣言から作り、find と共通の設定の後ろに、`--all` 専用の
/// 設定 (find_all にしか無いもの。`all_only` が true) を置く。各組の中は宣言の順。
pub(crate) static FIND: &[Setting] = &[
    Setting {
        param: Param {
            name: "metric",
            ty: Ty::Enum(&[
                "auto",
                "pixel",
                "pixel_rms",
                "zncc",
                "ncc",
                "ssd",
                "ssd_normed",
                "ccorr",
                "ccoeff",
                "sad",
                "sad_normed",
                "exact",
            ]),
            required: false,
            null: false,
        },
        long: "metric",
        all_only: false,
        value_name: "METRIC",
        help: "Metric [default: auto]",
        long_help: "Metric.\n\nValue: auto, pixel, pixel_rms, zncc, ncc, ssd, ssd_normed, ccorr, ccoeff,\nsad, sad_normed or exact. Default: auto.",
    },
    Setting {
        param: Param {
            name: "threshold",
            ty: Ty::F64,
            required: false,
            null: true,
        },
        long: "threshold",
        all_only: false,
        value_name: "THRESHOLD",
        help: "Score a match must reach (at least for higher-is-better metrics, at most for lower-is-better ones)",
        long_help: "Score a match must reach (at least for higher-is-better metrics, at most for\nlower-is-better ones).\n\nValue: number or none. Default: the default of the metric: 0.8 for zncc, ncc\nand sad_normed, 0.95 for pixel and pixel_rms, 1 for exact; auto uses the\nselected metric; the other metrics need a value; none: no threshold: the\nbest position is a match whatever its score. With --all and --threshold\nnone, every position is a candidate regardless of score. Only overlap\nsuppression and --limit restrict the results.",
    },
    Setting {
        param: Param {
            name: "tolerance",
            ty: Ty::F64,
            required: false,
            null: false,
        },
        long: "tolerance",
        all_only: false,
        value_name: "TOLERANCE",
        help: "Allowed difference per sample for exact, as a fraction of the maximum (255 for u8, 65535 for u16, 1 for f32): a sample matches when difference / maximum ≤ tolerance (tolerance × maximum is not rounded) [default: 0]",
        long_help: "Allowed difference per sample for exact, as a fraction of the maximum (255\nfor u8, 65535 for u16, 1 for f32): a sample matches when difference /\nmaximum ≤ tolerance (tolerance × maximum is not rounded).\n\nValue: number. Default: 0. Unit: normalized (0 to 1). Range: ≥ 0.",
    },
    Setting {
        param: Param {
            name: "roi",
            ty: Ty::Rect,
            required: false,
            null: false,
        },
        long: "roi",
        all_only: false,
        value_name: "X,Y,WIDTH,HEIGHT",
        help: "Area to search",
        long_help: "Area to search. Results are in the coordinates of the whole image.\n\nValue: x,y,width,height. Default: the whole image.",
    },
    Setting {
        param: Param {
            name: "mask",
            ty: Ty::Mask,
            required: false,
            null: false,
        },
        long: "mask",
        all_only: false,
        value_name: "MASK",
        help: "With \"alpha\", use positive template alpha (all pixels if absent) [default: alpha]",
        long_help: "With \"alpha\", use positive template alpha (all pixels if absent). With\n\"off\", use all pixels. A mask image must match the template size. Use a\npixel if any color or gray channel is positive. Ignore the mask's alpha. NaN\nand negative f32 values do not count.\n\nValue: alpha, off or an image file. Default: alpha.",
    },
    Setting {
        param: Param {
            name: "deadline",
            ty: Ty::Seconds,
            required: false,
            null: false,
        },
        long: "deadline",
        all_only: false,
        value_name: "SECONDS",
        help: "Time limit, counted from the call",
        long_help: "Time limit, counted from the call. When it passes, the search stops at\nwhatever stage it is in with a TimeLimit error and returns no partial\nresult. A cancel request comes first.\n\nValue: seconds. Default: no time limit. Unit: seconds. Range: ≥ 0.",
    },
    Setting {
        param: Param {
            name: "max_overlap",
            ty: Ty::F64,
            required: false,
            null: false,
        },
        long: "max-overlap",
        all_only: true,
        value_name: "MAX_OVERLAP",
        help: "Largest overlap kept by non-maximum suppression; 1 or more keeps every match (with --all) [default: 0.3]",
        long_help: "Largest overlap kept by non-maximum suppression; 1 or more keeps every\nmatch.\n\nValue: number. Default: 0.3. Unit: IoU. Range: ≥ 0. Only with --all.",
    },
    Setting {
        param: Param {
            name: "limit",
            ty: Ty::UInt(usize::MAX as u64, None),
            required: false,
            null: false,
        },
        long: "limit",
        all_only: true,
        value_name: "LIMIT",
        help: "Most matches to return, best first (with --all)",
        long_help: "Most matches to return, best first.\n\nValue: integer. Default: no limit. Only with --all.",
    },
];

/// convert の出力の設定のオプション (save の param)。
pub(crate) static OUTPUT: &[Setting] = &[
    Setting {
        param: Param {
            name: "format",
            ty: Ty::Enum(&["png", "jpeg", "webp", "bmp"]),
            required: false,
            null: false,
        },
        long: "format",
        all_only: false,
        value_name: "FORMAT",
        help: "File format",
        long_help: "File format.\n\nValue: png, jpeg, webp or bmp. Default: decided by the file extension.",
    },
    Setting {
        param: Param {
            name: "quality",
            ty: Ty::UInt(u8::MAX as u64, Some((1, 100))),
            required: false,
            null: false,
        },
        long: "quality",
        all_only: false,
        value_name: "QUALITY",
        help: "JPEG quality",
        long_help: "JPEG quality. Below 90, color is stored at half the resolution in each\ndirection (4:2:0). Ignored by the other formats.\n\nValue: integer. Default: 90. Range: 1 to 100.",
    },
    Setting {
        param: Param {
            name: "compression",
            ty: Ty::UInt(u8::MAX as u64, Some((0, 9))),
            required: false,
            null: false,
        },
        long: "compression",
        all_only: false,
        value_name: "COMPRESSION",
        help: "PNG compression level",
        long_help: "PNG compression level. Level 0 stores pixels uncompressed, 1–2 favor speed,\nand 3–9 use zlib-rs. Compared with miniz_oxide, photos usually encode\nfaster. For large areas of solid color, 3–6 can produce larger files and 9\ncan take longer to produce a smaller file. Other formats ignore this\nsetting.\n\nValue: integer. Default: the encoder's default (about 6). Range: 0 to 9.",
    },
    Setting {
        param: Param {
            name: "sync_new_file",
            ty: Ty::Bool,
            required: false,
            null: false,
        },
        long: "sync-new-file",
        all_only: false,
        value_name: "SYNC_NEW_FILE",
        help: "Wait for disk sync on new files [default: true]",
        long_help: "Wait for disk sync on new files. With false, skip it where hard links work.\nA power loss can leave an incomplete file and delayed disk space errors may\ngo undetected. Replacements always wait.\n\nValue: true or false. Default: true.",
    },
];

/// `find` の設定。値の無い設定は宣言の既定値にする。
pub(crate) fn find(matches: &clap::ArgMatches) -> miwake::Result<miwake::matching::MatchOptions> {
    let metric = match crate::syntax::setting(matches, "metric") {
        Some(v) => <miwake::matching::Metric as crate::syntax::FromVal>::from_val(v),
        None => miwake::matching::Metric::Auto,
    };
    let threshold = match crate::syntax::setting(matches, "threshold") {
        None => miwake::matching::Threshold::Default,
        Some(crate::syntax::Val::Null) => miwake::matching::Threshold::Off,
        Some(v) => miwake::matching::Threshold::Value(<f64 as crate::syntax::FromVal>::from_val(v)),
    };
    let tolerance = match crate::syntax::setting(matches, "tolerance") {
        Some(v) => <f64 as crate::syntax::FromVal>::from_val(v),
        None => 0.0,
    };
    let roi = crate::syntax::setting(matches, "roi")
        .map(<miwake::Rect as crate::syntax::FromVal>::from_val);
    let mask = match crate::syntax::setting(matches, "mask") {
        Some(v) => crate::input::mask(v)?,
        None => miwake::matching::MaskMode::Alpha,
    };
    let deadline = crate::syntax::setting(matches, "deadline")
        .map(<std::time::Duration as crate::syntax::FromVal>::from_val);
    let options = miwake::matching::MatchOptions {
        metric,
        threshold,
        tolerance,
        roi,
        mask,
        deadline,
        ..miwake::matching::MatchOptions::default()
    };
    Ok(options)
}

/// `find_all` (`--all`) の設定。値の無い設定は宣言の既定値にする。
pub(crate) fn find_all(
    matches: &clap::ArgMatches,
) -> miwake::Result<miwake::matching::MatchOptions> {
    let metric = match crate::syntax::setting(matches, "metric") {
        Some(v) => <miwake::matching::Metric as crate::syntax::FromVal>::from_val(v),
        None => miwake::matching::Metric::Auto,
    };
    let threshold = match crate::syntax::setting(matches, "threshold") {
        None => miwake::matching::Threshold::Default,
        Some(crate::syntax::Val::Null) => miwake::matching::Threshold::Off,
        Some(v) => miwake::matching::Threshold::Value(<f64 as crate::syntax::FromVal>::from_val(v)),
    };
    let tolerance = match crate::syntax::setting(matches, "tolerance") {
        Some(v) => <f64 as crate::syntax::FromVal>::from_val(v),
        None => 0.0,
    };
    let roi = crate::syntax::setting(matches, "roi")
        .map(<miwake::Rect as crate::syntax::FromVal>::from_val);
    let mask = match crate::syntax::setting(matches, "mask") {
        Some(v) => crate::input::mask(v)?,
        None => miwake::matching::MaskMode::Alpha,
    };
    let max_overlap = match crate::syntax::setting(matches, "max_overlap") {
        Some(v) => <f64 as crate::syntax::FromVal>::from_val(v),
        None => 0.3,
    };
    let limit =
        crate::syntax::setting(matches, "limit").map(<usize as crate::syntax::FromVal>::from_val);
    let deadline = crate::syntax::setting(matches, "deadline")
        .map(<std::time::Duration as crate::syntax::FromVal>::from_val);
    let options = miwake::matching::MatchOptions {
        metric,
        threshold,
        tolerance,
        roi,
        mask,
        max_overlap,
        limit,
        deadline,
        ..miwake::matching::MatchOptions::default()
    };
    Ok(options)
}

/// 書き出しの形式と設定 (`save` の引数)。値の無い設定は宣言の既定値にする。
pub(crate) fn save(
    matches: &clap::ArgMatches,
) -> miwake::Result<(
    Option<miwake::codec::FileFormat>,
    miwake::codec::EncodeOptions,
    bool,
)> {
    let format = crate::syntax::setting(matches, "format")
        .map(<miwake::codec::FileFormat as crate::syntax::FromVal>::from_val);
    let quality =
        crate::syntax::setting(matches, "quality").map(<u8 as crate::syntax::FromVal>::from_val);
    let compression = crate::syntax::setting(matches, "compression")
        .map(<u8 as crate::syntax::FromVal>::from_val);
    let options = miwake::codec::EncodeOptions {
        quality,
        compression,
    };
    let sync_new_file = match crate::syntax::setting(matches, "sync_new_file") {
        Some(v) => <bool as crate::syntax::FromVal>::from_val(v),
        None => true,
    };
    Ok((format, options, sync_new_file))
}

impl crate::syntax::FromVal for miwake::matching::Metric {
    fn from_val(v: &crate::syntax::Val) -> miwake::matching::Metric {
        match v {
            crate::syntax::Val::Name("auto") => miwake::matching::Metric::Auto,
            crate::syntax::Val::Name("pixel") => miwake::matching::Metric::Pixel,
            crate::syntax::Val::Name("pixel_rms") => miwake::matching::Metric::PixelRms,
            crate::syntax::Val::Name("zncc") => miwake::matching::Metric::Zncc,
            crate::syntax::Val::Name("ncc") => miwake::matching::Metric::Ncc,
            crate::syntax::Val::Name("ssd") => miwake::matching::Metric::Ssd,
            crate::syntax::Val::Name("ssd_normed") => miwake::matching::Metric::SsdNormed,
            crate::syntax::Val::Name("ccorr") => miwake::matching::Metric::Ccorr,
            crate::syntax::Val::Name("ccoeff") => miwake::matching::Metric::Ccoeff,
            crate::syntax::Val::Name("sad") => miwake::matching::Metric::Sad,
            crate::syntax::Val::Name("sad_normed") => miwake::matching::Metric::SadNormed,
            crate::syntax::Val::Name("exact") => miwake::matching::Metric::Exact,
            other => unreachable!("the parser reads only metric values: {other:?}"),
        }
    }
}

impl crate::syntax::FromVal for miwake::codec::FileFormat {
    fn from_val(v: &crate::syntax::Val) -> miwake::codec::FileFormat {
        match v {
            crate::syntax::Val::Name("png") => miwake::codec::FileFormat::Png,
            crate::syntax::Val::Name("jpeg") => miwake::codec::FileFormat::Jpeg,
            crate::syntax::Val::Name("webp") => miwake::codec::FileFormat::WebP,
            crate::syntax::Val::Name("bmp") => miwake::codec::FileFormat::Bmp,
            other => unreachable!("the parser reads only file_format values: {other:?}"),
        }
    }
}

/// 宣言の例 (Pipeline の JSON) と、同じ意味のオプション。
#[cfg(test)]
pub(crate) static EXAMPLES: &[(&str, &[&str])] = &[
    (
        "{\"op\": \"crop\", \"x\": 100, \"y\": 80, \"width\": 640, \"height\": 360}",
        &["--crop", "100,80,640,360"],
    ),
    (
        "{\"op\": \"pad\", \"left\": 8, \"top\": 8, \"right\": 8, \"bottom\": 8, \"mode\": \"edge\"}",
        &["--pad", "8,8,8,8,edge"],
    ),
    ("{\"op\": \"flip_vertical\"}", &["--flip-vertical"]),
    ("{\"op\": \"flip_horizontal\"}", &["--flip-horizontal"]),
    ("{\"op\": \"rotate90\", \"turns\": 3}", &["--rotate90", "3"]),
    (
        "{\"op\": \"resize\", \"width\": 320}",
        &["--resize", "320x"],
    ),
    (
        "{\"op\": \"gray\", \"weights\": \"bt709\"}",
        &["--gray=bt709"],
    ),
    ("{\"op\": \"to\", \"layout\": \"bgra\"}", &["--to", "bgra"]),
    ("{\"op\": \"premultiply\"}", &["--premultiply"]),
    ("{\"op\": \"unpremultiply\"}", &["--unpremultiply"]),
    (
        "{\"op\": \"depth\", \"type\": \"f32\"}",
        &["--depth", "f32"],
    ),
    ("{\"op\": \"channel\", \"i\": 3}", &["--channel", "3"]),
    (
        "{\"op\": \"levels\", \"black\": 0.1, \"white\": 0.9, \"gamma\": 1.2}",
        &["--levels", "0.1,0.9,1.2"],
    ),
    ("{\"op\": \"gamma\", \"g\": 2.2}", &["--gamma", "2.2"]),
    (
        "{\"op\": \"brightness_contrast\", \"brightness\": 0.1, \"contrast\": 0.2}",
        &["--brightness-contrast", "0.1,0.2"],
    ),
    (
        "{\"op\": \"curves\", \"points\": [[0, 0], [0.5, 0.6], [1, 1]]}",
        &["--curves", "0:0,0.5:0.6,1:1"],
    ),
    ("{\"op\": \"auto_level\"}", &["--auto-level"]),
    (
        "{\"op\": \"contrast_stretch\", \"black\": 0.01, \"white\": 0.01}",
        &["--contrast-stretch", "0.01,0.01"],
    ),
    ("{\"op\": \"normalize\"}", &["--normalize"]),
    ("{\"op\": \"invert\"}", &["--invert"]),
    (
        "{\"op\": \"threshold\", \"value\": 0.5}",
        &["--threshold", "0.5"],
    ),
    (
        "{\"op\": \"posterize\", \"levels\": 4}",
        &["--posterize", "4"],
    ),
    (
        "{\"op\": \"lut\", \"table\": [0, 0.2, 1]}",
        &["--lut", "0,0.2,1"],
    ),
    (
        "{\"op\": \"draw_rect\", \"rect\": {\"x\": 10, \"y\": 10, \"width\": 50, \"height\": 30}, \"color\": [1, 0, 0], \"thickness\": 2}",
        &["--draw-rect", "10,10,50,30,1,0,0,thickness=2"],
    ),
    (
        "{\"op\": \"draw_circle\", \"center\": [30, 20], \"radius\": 12, \"color\": [1, 0, 0], \"thickness\": 3}",
        &["--draw-circle", "30,20,12,1,0,0,thickness=3"],
    ),
];
