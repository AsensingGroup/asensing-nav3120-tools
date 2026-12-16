"""Canonical report limitations and their Chinese translations."""

_ANALYZE_ZH = {
    "No truth track or static PPP reference was supplied: absolute accuracy is not evaluated.":
        "没有真值轨迹或静态 PPP 参考，无法验证绝对精度。",
    "GGA only: RTK re-solve, ephemeris selection and differential link state are not evaluated.":
        "GGA 分析未评估 RTK 重算、星历选择或差分链路状态。",
}
ANALYZE_LIMITATIONS = tuple(_ANALYZE_ZH)

_RTCM_ZH = {
    "RTCM MSM timestamps are observation time, not host receive time.":
        "RTCM MSM 时间是观测时间，不是主机接收时间。",
    "Frame integrity alone does not prove network health or RTK fixability.":
        "帧完整性不能单独证明网络正常或 RTK 可以固定。",
    "GNSS time-of-week fields are compared as transmitted, without converting between constellations' time references.":
        "GNSS 周内时间按报文值比较，未转换不同星座的时间基准。",
    "Consecutive MSM frames with the same type and epoch may contain different observations.":
        "同类型同历元的连续 MSM 帧可能携带不同观测。",
    "Week placement is inferred from nearby epochs; separations over half a week are ambiguous.":
        "周次由相邻历元推断，间隔超过半周时存在歧义。",
}
RTCM_LIMITATIONS = tuple(_RTCM_ZH)

LIMITATION_ABSOLUTE_ACCURACY = "Absolute accuracy cannot be established without a truth track or static PPP reference."
_DIAGNOSE_ZH = {
    "Completed means first-line evaluation finished, not that the device is fault-free.":
        "一级评估完成不代表设备无故障。",
    LIMITATION_ABSOLUTE_ACCURACY: "没有真值轨迹或静态 PPP 参考，无法验证绝对精度。",
    "Report summaries do not establish whether phenomena occurred at the same time.":
        "报告摘要不能证明不同现象同时发生。",
}
DIAGNOSE_LIMITATIONS = tuple(_DIAGNOSE_ZH)

_ACCURACY_REFERENCE_FRAME = (
    "The reference and estimate must share a WGS84 frame and the same physical reference point; no lever-arm correction is applied."
)
_ACCURACY_SHARED_ZH = {
    "Horizontal and vertical errors are local tangent-plane displacements, not surface distance and height difference.":
        "水平和垂直误差为局部切平面位移，不是地表距离和高程差。",
    "Excursions summarize consecutive observed fixes above the threshold; unobserved gaps are not interpolated.":
        "超阈值区间统计连续的已观测解，不对未观测时段插值。",
}
_ACCURACY_TIME_ZH = {
    "GGA carries no calendar date; midnight is unwrapped and the truth day is inferred from the initial UTC times.":
        "GGA 不含日期；跨午夜时间连续计数，根据首个 UTC 历元推定真值日期。",
    "Only distinct GGA fixes with valid checksums, supported nonzero quality, and usable coordinates and height are counted.":
        "仅统计校验通过、解质量为受支持的非零值、坐标和高度有效且时间不重复的 GGA 解。",
}
_ACCURACY_HEIGHT_ZH = {
    "GGA height is altitude plus geoid separation (zero if absent). RTCM 4074 receiver height uses the receiver-reported geoid separation when available.":
        "GGA 高度为海拔加大地水准面差，缺少时按零处理。RTCM 4074 接收机解的高度在可用时使用接收机上报的大地水准面差。",
}
ACCURACY_NMEA_LIMITATIONS = (
    *_ACCURACY_TIME_ZH, _ACCURACY_REFERENCE_FRAME, *_ACCURACY_HEIGHT_ZH, *_ACCURACY_SHARED_ZH,
)

_PROBE_ZH = {
    "Input probing checks frames, headers, and log signatures; it does not verify full payload decoding or positioning accuracy.":
        "输入探测检查帧结构、报文头和日志特征，不验证完整载荷解码或定位精度。",
    "When a scan byte limit is applied, formats appearing only after the scanned prefix are not observed.":
        "设置扫描字节上限时，仅出现在扫描前缀之后的格式不会被观测到。",
}
PROBE_LIMITATIONS = tuple(_PROBE_ZH)

LIMITATION_RTCM_DISCONNECT = (
    "RTCM timestamps are observation time, not host receive time; network disconnect cannot be proven."
)
LIMITATION_GGA_DIFF_AGE = (
    "An exceeded GGA differential age does not measure network latency "
    "or distinguish missing and rejected updates."
)
LIMITATION_RTCM_REPEATED_EPOCHS = (
    "Repeated RTCM epochs may contain different observations, and time reference differences may affect ordering."
)
LIMITATION_GGA_WEAK_SIGNAL = (
    "GGA lacks per-satellite C/N0; satellite count and HDOP do not establish weak signal."
)
LIMITATION_EPHEMERIS_SOURCE = "Ephemeris may arrive via another stream or internal receiver navigation data."
LIMITATION_SPP_IONO_MISSING = (
    "Absence of RTCM 888 ionospheric subtypes does not prove the receiver lacked an internal ionospheric model "
    "or establish root cause; cross-check vertical bias and reference solutions."
)
LIMITATION_VERTICAL_BIAS_REFERENCE = (
    "Large single-point vertical error can result from missing ionospheric corrections or an inconsistent "
    "reference height datum; cross-check against a reference device or receiver solution."
)
LIMITATION_INPUT_OR_EXECUTION = (
    "Input and execution diagnostics do not identify the underlying configuration or transport fault."
)

_SIGNAL_ZH = {
    "GSV reports per-satellite C/N0 and elevation without pseudorange or carrier-phase residuals.": (
        "GSV 仅报告逐卫星载噪比和高度角，不含伪距或载波相位残差。"
    ),
    "GSV alone cannot distinguish antenna defects from environmental blockage or RF interference.": (
        "仅凭 GSV 无法区分天线缺陷、环境遮挡或射频干扰。"
    ),
}
SIGNAL_LIMITATIONS = tuple(_SIGNAL_ZH)

LIMITATION_ZH: dict[str, str] = {
    **_ANALYZE_ZH,
    **_RTCM_ZH,
    **_DIAGNOSE_ZH,
    **_PROBE_ZH,
    **_SIGNAL_ZH,
    **_ACCURACY_SHARED_ZH,
    **_ACCURACY_TIME_ZH,
    **_ACCURACY_HEIGHT_ZH,
    _ACCURACY_REFERENCE_FRAME: "参考解和估计解需使用同一 WGS84 参考框架和物理参考点，不做杆臂补偿。",
    LIMITATION_RTCM_DISCONNECT: "RTCM 时间是观测时间，不是主机接收时间，不能证明网络断开。",
    LIMITATION_GGA_DIFF_AGE: "GGA 差分龄期超限不能衡量网络时延，也不能区分更新缺失与被拒收。",
    LIMITATION_RTCM_REPEATED_EPOCHS: "重复 RTCM 历元可能包含不同观测，时间基准差异可能影响顺序。",
    LIMITATION_GGA_WEAK_SIGNAL: "GGA 不含逐卫星载噪比，卫星数和 HDOP 不能证明信号弱。",
    LIMITATION_EPHEMERIS_SOURCE: "星历可能由其他流或接收机内部导航数据提供。",
    LIMITATION_SPP_IONO_MISSING: "未检出 RTCM 888 电离层子类型，不能证明接收机缺少内部电离层模型或确定根因；应核对垂直偏差和参考解。",
    LIMITATION_VERTICAL_BIAS_REFERENCE: "单点定位垂直误差较大可能源于电离层改正缺失或参考高度基准不一致；应使用参考设备或接收机解算结果交叉核对。",
    LIMITATION_INPUT_OR_EXECUTION: "输入和执行诊断不能确定具体的配置或传输故障。",
}
