import AppKit
import UniformTypeIdentifiers
import WebKit

final class ChartWebView: WKWebView {
    var onChartDrop: ((URL) -> Void)?

    private func chartURL(_ sender: NSDraggingInfo) -> URL? {
        let options: [NSPasteboard.ReadingOptionKey: Any] = [.urlReadingFileURLsOnly: true]
        guard let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: options) as? [URL],
              urls.count == 1, let url = urls.first,
              ["pez", "zip"].contains(url.pathExtension.lowercased()) else { return nil }
        return url
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        if chartURL(sender) != nil { return .copy }
        return super.draggingEntered(sender)
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation {
        if chartURL(sender) != nil { return .copy }
        return super.draggingUpdated(sender)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        if let url = chartURL(sender) {
            onChartDrop?(url)
            return true
        }
        return super.performDragOperation(sender)
    }
}

final class Desktop: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate {
    private var window: NSWindow!
    private var web: WKWebView!
    private var replayWindow: NSWindow?
    private var engine: Process?
    private var output: Pipe?
    private var buffer = Data()
    private var server: URL?
    private var pendingFile: URL?
    private var loaded = false
    private var closing = false
    private var status: NSTextField!
    private var root: URL!

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        let menu = NSMenu()
        let appItem = NSMenuItem()
        menu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About PhiraMind", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit PhiraMind", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        let fileItem = NSMenuItem()
        menu.addItem(fileItem)
        let fileMenu = NSMenu(title: "File")
        let open = NSMenuItem(title: "Open Chart…", action: #selector(openChart), keyEquivalent: "o")
        open.target = self
        fileMenu.addItem(open)
        fileItem.submenu = fileMenu
        NSApp.mainMenu = menu

        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1350, height: 900),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "PhiraMind"
        window.minSize = NSSize(width: 780, height: 650)
        window.center()
        window.isReleasedWhenClosed = false
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.defaultWebpagePreferences.allowsContentJavaScript = true
        let chartView = ChartWebView(frame: .zero, configuration: config)
        chartView.registerForDraggedTypes([.fileURL])
        chartView.onChartDrop = { [weak self] file in self?.importChart(file) }
        web = chartView
        web.navigationDelegate = self
        web.uiDelegate = self
        web.autoresizingMask = [.width, .height]
        let holder = NSView(frame: window.contentView!.bounds)
        web.frame = holder.bounds
        holder.addSubview(web)
        status = NSTextField(labelWithString: "Starting PhiraMind…")
        status.font = .systemFont(ofSize: 25, weight: .medium)
        status.alignment = .center
        status.maximumNumberOfLines = 5
        status.translatesAutoresizingMaskIntoConstraints = false
        holder.addSubview(status)
        NSLayoutConstraint.activate([
            status.centerXAnchor.constraint(equalTo: holder.centerXAnchor),
            status.centerYAnchor.constraint(equalTo: holder.centerYAnchor),
            status.widthAnchor.constraint(lessThanOrEqualTo: holder.widthAnchor, multiplier: 0.85)
        ])
        window.contentView = holder
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        startEngine()
    }

    private func startEngine() {
        guard let rootPath = Bundle.main.object(forInfoDictionaryKey: "PhiraMindRepository") as? String else {
            status.stringValue = "Missing PhiraMind repository location."
            return
        }
        root = URL(fileURLWithPath: rootPath, isDirectory: true)
        let launcher = root.appendingPathComponent("PhiraMind Studio.command")
        guard FileManager.default.isReadableFile(atPath: launcher.path) else {
            status.stringValue = "The PhiraMind repository was moved. Rebuild the app from the project."
            return
        }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/bash")
        proc.arguments = [launcher.path, "--desktop", "--no-browser", "--out", root.appendingPathComponent("data/desktop/runs").path]
        proc.currentDirectoryURL = root
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        output = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil; return }
            DispatchQueue.main.async { self?.receive(data) }
        }
        proc.terminationHandler = { [weak self] process in
            DispatchQueue.main.async {
                guard let self = self else { return }
                if self.closing { NSApp.reply(toApplicationShouldTerminate: true) }
                else if self.server == nil { self.status.stringValue = "PhiraMind could not start (exit \(process.terminationStatus)). Open the repository launcher for details." }
                else { self.status.stringValue = "PhiraMind has closed. Reopen the app to start another session."; self.status.isHidden = false }
            }
        }
        do { try proc.run(); engine = proc }
        catch { status.stringValue = error.localizedDescription }
    }

    private func receive(_ data: Data) {
        buffer.append(data)
        while let end = buffer.firstIndex(of: 10) {
            let line = String(decoding: buffer[..<end], as: UTF8.self)
            buffer.removeSubrange(...end)
            if line.hasPrefix("Open http://127.0.0.1:"), let url = URL(string: String(line.dropFirst(5))) {
                server = url
                web.load(URLRequest(url: url))
            }
        }
        if buffer.count > 65536 { buffer.removeAll() }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard webView === web else { return }
        status.isHidden = true
        loaded = true
        if let file = pendingFile {
            pendingFile = nil
            // The page fetches its library on load; dispatch the file after it is ready.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { self.importChart(file) }
        }
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        guard webView === web else { return }
        status.stringValue = "Could not load PhiraMind. \(error.localizedDescription)"
        status.isHidden = false
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        guard let url = navigationAction.request.url, url.host == "127.0.0.1",
              url.port == server?.port else { return nil }
        let viewer = WKWebView(frame: .zero, configuration: configuration)
        viewer.uiDelegate = self
        viewer.navigationDelegate = self
        let panel = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1200, height: 820),
                             styleMask: [.titled, .closable, .miniaturizable, .resizable],
                             backing: .buffered, defer: false)
        panel.title = "PhiraMind — Replay"
        panel.isReleasedWhenClosed = false
        panel.contentView = viewer
        panel.center()
        replayWindow?.close()
        replayWindow = panel
        panel.makeKeyAndOrderFront(nil)
        return viewer
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [UTType(filenameExtension: "pez") ?? .data, .zip]
        panel.beginSheetModal(for: window) { completionHandler($0 == .OK ? panel.urls : nil) }
    }

    @objc private func openChart() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [UTType(filenameExtension: "pez") ?? .data, .zip]
        panel.beginSheetModal(for: window) { response in
            if response == .OK, let url = panel.url { self.importChart(url) }
        }
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        if let chart = urls.first { importChart(chart) }
    }

    private func importChart(_ file: URL) {
        guard ["pez", "zip"].contains(file.pathExtension.lowercased()) else {
            alert("Choose a .pez or .zip chart package."); return
        }
        guard loaded, let server = server else { pendingFile = file; return }
        guard let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize,
              size > 0, size <= 128 * 1024 * 1024 else {
            alert("Choose a chart package smaller than 128 MB."); return
        }
        var request = URLRequest(url: server.appendingPathComponent("import"))
        request.httpMethod = "POST"
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.setValue("http://127.0.0.1:\(server.port!)", forHTTPHeaderField: "Origin")
        URLSession.shared.uploadTask(with: request, fromFile: file) { [weak self] data, response, error in
            DispatchQueue.main.async {
                guard let self = self else { return }
                if let error = error { self.alert(error.localizedDescription); return }
                guard let data = data, let response = response as? HTTPURLResponse,
                      let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                    self.alert("The chart could not be imported."); return
                }
                guard response.statusCode == 200 else { self.alert(json["error"] as? String ?? "Import failed."); return }
                guard let encoded = try? JSONSerialization.data(withJSONObject: json), let value = String(data: encoded, encoding: .utf8) else { return }
                self.web.evaluateJavaScript("window.phiraImported(\(value))") { _, error in
                    if let error = error { self.alert(error.localizedDescription) }
                }
            }
        }.resume()
    }

    private func alert(_ message: String) {
        let alert = NSAlert()
        alert.messageText = "PhiraMind"
        alert.informativeText = message
        alert.beginSheetModal(for: window)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let engine = engine, engine.isRunning else { return .terminateNow }
        if closing { return .terminateLater }
        closing = true
        engine.interrupt()
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) {
            if engine.isRunning { engine.terminate() }
        }
        return .terminateLater
    }
}

let delegate = Desktop()
NSApplication.shared.delegate = delegate
NSApplication.shared.run()
