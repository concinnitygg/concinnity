// Whether a float is NaN, infinite or finite, read from its bits. WGSL cannot
// represent either value, so its translator refuses isnan, isinf and isfinite.
#ifndef FLOAT_CLASS_SPLICED
#define FLOAT_CLASS_SPLICED

static const uint FLOAT_EXPONENT_BITS = 0x7f800000u;
static const uint FLOAT_MAGNITUDE_BITS = 0x7fffffffu;

bool float_is_inf(float x)
{
    return (asuint(x) & FLOAT_MAGNITUDE_BITS) == FLOAT_EXPONENT_BITS;
}

bool3 float_is_nan(float3 x)
{
    return (asuint(x) & FLOAT_MAGNITUDE_BITS) > FLOAT_EXPONENT_BITS;
}

bool float_is_nan(float x)
{
    return (asuint(x) & FLOAT_MAGNITUDE_BITS) > FLOAT_EXPONENT_BITS;
}

bool3 float_is_finite(float3 x)
{
    return (asuint(x) & FLOAT_EXPONENT_BITS) != FLOAT_EXPONENT_BITS;
}

#endif
