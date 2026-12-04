# C192 iPhone 采集

在 iPhone Safari 中采集加速度计和陀螺仪数据，生成可直接上传到 C192 的 CSV。静态页面可独立部署。采集数据只在手机浏览器中处理，下载和分享由用户触发。

## iPhone → Windows

1. 用 iPhone 的 Safari 打开 HTTPS 采集页，点「开始采集」并允许访问运动传感器。 [打开 iPhone 采集页](https://aps360-c192-iphone-capture.blushthrush9.chatgpt.site)
2. 页面读到六轴数据后开始倒计时。把手机固定在腰侧，屏幕朝外，从屏幕正面看右侧长边朝上。保持页面在前台，连续做同一个动作，直到页面显示完成。检查、倒计时和录制期间均可点 **Cancel capture**。
3. 下载 CSV 并从 iPhone 的「文件」中找到它。同一页面内，失败或取消重录后仍可下载上一次成功的 CSV。偶尔传输可放到 iCloud Drive 后在 Windows 浏览器下载，频繁传输可用同一局域网中的 LocalSend。 [Apple 下载说明](https://support.apple.com/en-us/102440) · [iCloud Drive](https://www.icloud.com/iclouddrive/) · [LocalSend](https://localsend.org/download)
4. 在 Windows 启动 C192，点 **Choose CSV** 选择原文件，选 **Both sensors** 并运行预测。 [C192 使用说明](../../README.md#demo)

## 本地预览和部署

在本目录运行下列命令。需要 Node.js 20 或以上版本，无需安装依赖。

```powershell
node scripts/preview.mjs
node --test tests/*.test.mjs
```

Windows 预览地址为 `http://127.0.0.1:4173/`，用于检查界面。手机测试时，把 `dist/` 原样部署到支持 HTTPS 的静态站点，用 Safari 直接打开站点链接。静态托管应将 `.mjs` 作为 JavaScript 提供。Safari 的运动传感器权限需要安全上下文，Windows 本地回环地址只用于电脑预览。 [W3C 运动传感器规范](https://www.w3.org/TR/orientation-event/#devicemotion-event)

## 数据处理

- 保留运动事件时间戳，检查六轴、时间覆盖、有效帧率和帧间缺口，按 20 ms 间隔重采样。录制约 4 秒，在连续数据上滤波后从中间取 128 点。初始阈值为有效覆盖至少 3.8 秒、平均事件频率至少 45 Hz、最长间隔不超过 60 ms。
- 使用三点中值滤波和三阶 20 Hz Butterworth 低通，参照 UCI HAR 的原始数据协议。三点中值滤波在端点复制边界值，低通滤波以首个中值初始化为稳态。 [信号模块](dist/signal.mjs) · [UCI HAR 原始论文](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)
- 加速度保留重力，以 `g` 导出。初始映射把 iPhone WebKit/Core Motion 加速度的三个符号反转，匹配训练设备的 Android 加速度方向。角速度用 WebKit 的 X/Y/Z 轴序并转为 `rad/s`。佩戴朝向的初始参考为 UCI HAR 站立信号的主重力分量 `+X`。 [WebKit iOS 实现](https://github.com/WebKit/WebKit/blob/main/Source/WebCore/platform/ios/WebCoreMotionManager.mm#L212-L227) · [Android 运动传感器单位与方向](https://developer.android.com/develop/sensors-and-location/sensors/sensors_motion#sensors-motion-accel)
- CSV 包含固定表头和 128 行、每行 6 个数值。时间戳只用于处理。C192 在预测时应用训练集统计量。 [现有 CSV 模板](../../aps360_har/web/template.csv)

## 真机验收

自动化测试使用模拟传感器数据。首次用目标 iPhone 测试时，记录型号、iOS 版本、采样率与最大帧间隔。先做六面静置和逐轴旋转，核对约 `1 g`、接近 `0 rad/s` 的静置角速度、轴序和符号。再将腰侧站立与步行的真机 CSV 原样传到 Windows，确认 C192 能返回预测，并记录预测与真实动作是否一致。
