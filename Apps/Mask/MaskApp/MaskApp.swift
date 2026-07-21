import SwiftUI

@main
struct MaskApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(model)
                .frame(minWidth: 900, minHeight: 560)
        }
        Settings {
            SettingsView()
                .environment(model)
        }
    }
}
