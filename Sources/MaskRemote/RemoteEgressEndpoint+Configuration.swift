import Foundation
import MaskCore

extension RemoteBackendConfiguration {
    /// 這份設定實際會把資料送到哪裡、送出哪幾類。
    ///
    /// 依賴方向是 MaskRemote → MaskCore，所以 `RemoteEgressEndpoint` 是 MaskCore 的
    /// 純型別，轉換寫在這一側。
    public var egressEndpoint: RemoteEgressEndpoint {
        let host = baseURL.host(percentEncoded: false) ?? ""
        return RemoteEgressEndpoint(
            host: host,
            isEncrypted: baseURL.scheme?.lowercased() == "https",
            isLoopback: RemoteBackendConfiguration.isLoopbackHost(host),
            sendsBearerToken: bearerToken != nil,
            sendsHotwords: hotwordPolicy == .send)
    }
}
