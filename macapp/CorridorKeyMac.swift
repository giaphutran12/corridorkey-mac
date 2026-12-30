import SwiftUI
import AppKit
import AVKit
import UniformTypeIdentifiers

struct Clip: Identifiable, Equatable {
    let id=UUID()
    let url: URL
}

final class Keyer: ObservableObject {
    @Published var clips: [Clip] = []
    @Published var output: URL = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask).first!.appendingPathComponent("CorridorKey Outputs")
    @Published var runtime: URL = {
        let local = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".runtime")
        if FileManager.default.fileExists(atPath: local.appendingPathComponent(".venv/bin/python").path) { return local }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("CorridorKey Mac").appendingPathComponent("runtime")
    }()
    @Published var screen = "green"
    #if arch(x86_64)
    @Published var backend = "cpu"
    #else
    @Published var backend = "auto"
    #endif
    @Published var precision = "auto"
    @Published var format = "video"
    @Published var despill = 1.0
    @Published var jobs = 0
    @Published var window = 4
    @Published var hint: URL?
    @Published var status = "Ready"
    @Published var running = false
    @Published var log = ""
    @Published var preview: URL?
    @Published var lastFolder: URL?
    private var task: Process?
    private var pipe: Pipe?
    private var remainder = Data()
    private var lastRunResult: String?

    func add(_ urls:[URL]) {
        guard !running else { return }
        for url in urls where url.isFileURL && !clips.contains(where: {$0.url.standardizedFileURL == url.standardizedFileURL}) {
            clips.append(Clip(url:url.standardizedFileURL))
        }
    }
    func remove(_ clip: Clip) { if !running { clips.removeAll { $0.id == clip.id } } }
    func chooseFiles() {
        let panel=NSOpenPanel()
        panel.allowsMultipleSelection=true
        panel.canChooseFiles=true
        panel.canChooseDirectories=true
        panel.prompt="Add"
        if panel.runModal() == .OK { add(panel.urls) }
    }
    func chooseHint() {
        let panel=NSOpenPanel();panel.canChooseFiles=true;panel.canChooseDirectories=false
        panel.prompt="Choose first-frame matte"
        if panel.runModal() == .OK {hint=panel.url}
    }
    func chooseDirectory(_ isRuntime:Bool) {
        let panel=NSOpenPanel()
        panel.canChooseFiles=false
        panel.canChooseDirectories=true
        panel.prompt="Choose"
        panel.directoryURL=isRuntime ? runtime : output
        if panel.runModal() == .OK, let url=panel.url {
            if isRuntime { runtime=url } else { output=url }
        }
    }
    func start() {
        guard !running,!clips.isEmpty else { return }
        let python=runtime.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath:python.path),
              let script=Bundle.main.url(forResource:"ckmac",withExtension:"py") else {
            status="Runtime not installed. Select your .runtime folder."
            return
        }
        let task=Process();let pipe=Pipe()
        task.executableURL=python
        task.arguments = [script.path,"--runtime",runtime.path,"run"] + clips.map { $0.url.path } + ["--output-dir",output.path,"--backend",backend,"--precision",precision,
             "--screen",screen,"--format",format,"--despill",String(despill),
             "--jobs",String(jobs),"--window",String(window),"--outputs","alpha","checker","cutout"]
        if backend == "cpu" {task.arguments?.append("--experimental")}
        if let hint=hint {
            if clips.count != 1 {status="A matte hint requires one clip at a time.";return}
            task.arguments?.append(contentsOf:["--hint",hint.path])
        }
        var env=ProcessInfo.processInfo.environment
        env["PATH"]=runtime.appendingPathComponent(".bootstrap/bin").path+":"+runtime.appendingPathComponent(".venv/bin").path+":/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:"+(env["PATH"] ?? "")
        task.environment=env
        task.standardOutput=pipe; task.standardError=pipe
        self.task=task;self.pipe=pipe
        remainder=Data(); lastRunResult=nil; running=true; status="Preparing clips…";log="";preview=nil;lastFolder=nil
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data=handle.availableData
            if data.isEmpty { handle.readabilityHandler=nil;return }
            DispatchQueue.main.async {self?.consume(data)}
        }
        task.terminationHandler={ [weak self] process in
            DispatchQueue.main.async {
                guard let self=self else { return }
                self.running=false
                self.status = process.terminationStatus == 0 ? "All clips verified" : (self.lastRunResult ?? "Stopped or failed (see log)")
                self.task=nil
                self.pipe=nil
            }
        }
        do { try task.run() } catch { running=false;status=error.localizedDescription }
    }
    var hasRuntime: Bool {
        let fm=FileManager.default
        guard fm.isExecutableFile(atPath: runtime.appendingPathComponent(".venv/bin/python").path) else{return false}
        let general=["mps/infer.py","mps/weights/corridorkey_v2.safetensors","mps/weights/foundation_stats.safetensors","mps/vfms/moge/model.pt","mps/vfms/rvm/pretrain_rvm_small16_256_204031069.npz","mps/vfms/cradio/C-RADIOv4-SO400M/model.safetensors"]
        if general.allSatisfy({fm.fileExists(atPath:runtime.appendingPathComponent($0).path)}) {return true}
        let mlxRoot=runtime.appendingPathComponent("models-fp16/fp16/768x1280-t1")
        return fm.fileExists(atPath:runtime.appendingPathComponent("mlx/corridorkey_mlx/cli.py").path) && ["rvm","foundations","stage1","stage2"].allSatisfy {fm.fileExists(atPath:mlxRoot.appendingPathComponent($0+"/weights.safetensors").path) && fm.fileExists(atPath:mlxRoot.appendingPathComponent($0+"/graph.json").path)}
    }
    func installRuntime() {
        guard !running, let script=Bundle.main.url(forResource:"setup_mac",withExtension:"sh") else {return}
        let task=Process();let pipe=Pipe()
        task.executableURL=URL(fileURLWithPath:"/bin/bash")
        task.arguments=[script.path,runtime.path]
        task.standardOutput=pipe;task.standardError=pipe
        self.task=task;self.pipe=pipe;remainder=Data();running=true;status="Installing public runtime…";log=""
        pipe.fileHandleForReading.readabilityHandler={ [weak self] handle in
            let data=handle.availableData
            if data.isEmpty {handle.readabilityHandler=nil;return}
            DispatchQueue.main.async{self?.consume(data)}
        }
        task.terminationHandler={ [weak self] process in
            DispatchQueue.main.async {
                guard let self=self else{return}
                self.running=false;self.status=process.terminationStatus==0 ? "Runtime installed" : "Setup stopped or failed (see log)";self.task=nil;self.pipe=nil
            }
        }
        do {try task.run()} catch {running=false;status=error.localizedDescription}
    }
    private func consume(_ data:Data) {
        remainder.append(data)
        while let index=remainder.firstIndex(of:10) {
            let line=String(decoding:remainder[..<index],as:UTF8.self)
            remainder.removeSubrange(...index)
            if let parsed=try? JSONSerialization.jsonObject(with:Data(line.utf8)) as? [String:Any] {
                if let event=parsed["event"] as? String {
                    switch event {
                    case "plan":
                        let workers=parsed["workers"] as? Int ?? 0
                        if workers == 0 {
                            status=parsed["admission_error"] as? String ?? "No clips admitted"
                            lastRunResult=status
                        } else {
                            status="Processing with \(workers) worker(s)"
                        }
                    case "deferred":
                        let reason=parsed["error"] as? String ?? "Insufficient memory"
                        let input=parsed["input"] as? String ?? "Clip"
                        log += "Deferred \(URL(fileURLWithPath:input).lastPathComponent): \(reason)\n"
                    case "summary":
                        let verified=parsed["verified"] as? Int ?? 0
                        let deferred=parsed["deferred"] as? Int ?? 0
                        let failed=parsed["failed"] as? Int ?? 0
                        let cancelled=parsed["cancelled"] as? Bool ?? false
                        if deferred > 0 || failed > 0 || cancelled {
                            let message="\(verified) verified, \(deferred) deferred, \(failed) unsuccessful" + (cancelled ? " (stopped)" : " (see log)")
                            lastRunResult=message;status=message
                        }
                    case "progress":
                        if let s=parsed["line"] as? String, !s.isEmpty { log += s+"\n" }
                    case "complete":
                        if let path=parsed["destination"] as? String {lastFolder=URL(fileURLWithPath:path)}
                        if let outputs=parsed["outputs"] as? [[String:Any]],
                           let path=outputs.first(where:{$0["kind"] as? String == "checker"})?["path"] as? String,
                           path.hasSuffix(".mp4") {preview=URL(fileURLWithPath:path)}
                        log += "Verified output: "+(parsed["destination"] as? String ?? "")+"\n"
                    case "error","failed","cancelled":
                        let message=parsed["error"] as? String ?? event
                        log += message+"\n";status=message;lastRunResult=message
                    default: log += line+"\n"
                    }
                }
            } else {log += line+"\n"}
        }
        if log.count>24000 {log=String(log.suffix(24000))}
    }
    func stop() {
        guard let task=task, task.isRunning else {return}
        status="Stopping…";task.terminate()
    }
}

struct ContentView: View {
    @StateObject private var keyer=Keyer()
    @State private var dropActive=false
    @State private var player: AVPlayer?
    var body:some View {
        VStack(alignment:.leading,spacing:14) {
            HStack {
                VStack(alignment:.leading,spacing:4) {
                    Text("CorridorKey Mac").font(.system(size:28,weight:.semibold))
                    Text("Local GPU keying  /  Independent workflow").foregroundColor(.secondary)
                }
                Spacer()
                Text(keyer.status).font(.caption).padding(8).background(Color.secondary.opacity(0.14)).cornerRadius(6)
            }
            Divider()
            HStack(alignment:.top,spacing:18) {
                VStack(alignment:.leading,spacing:10) {
                    HStack {
                        Text("Clip queue").font(.headline)
                        Spacer()
                        Button("Add clips…",action:keyer.chooseFiles).disabled(keyer.running)
                    }
                    if keyer.clips.isEmpty {
                        VStack(spacing:10) {
                            Image(systemName:"film").font(.system(size:36))
                            Text("Drop video or image-sequence folders").font(.headline)
                            Text("Your originals are never changed.").font(.caption).foregroundColor(.secondary)
                        }.frame(maxWidth:.infinity,minHeight:170)
                            .background(dropActive ? Color.accentColor.opacity(0.14) : Color.secondary.opacity(0.08))
                            .cornerRadius(8)
                    } else {
                        ScrollView {
                            VStack(spacing:6) {
                                ForEach(keyer.clips) { clip in
                                    HStack {
                                        Image(systemName:"film")
                                        VStack(alignment:.leading){Text(clip.url.lastPathComponent).lineLimit(1);Text(clip.url.deletingLastPathComponent().path).font(.caption2).foregroundColor(.secondary).lineLimit(1)}
                                        Spacer()
                                        Button(action:{keyer.remove(clip)}){Image(systemName:"xmark.circle")}.buttonStyle(.borderless).disabled(keyer.running)
                                    }.padding(8).background(Color.secondary.opacity(0.08)).cornerRadius(6)
                                }
                            }
                        }.frame(minHeight:170)
                    }
                    HStack {
                        Text("Destination").font(.caption).foregroundColor(.secondary)
                        Spacer();Button("Choose…"){keyer.chooseDirectory(false)}.disabled(keyer.running)
                    }
                    Text(keyer.output.path).font(.caption).lineLimit(2)
                    HStack {
                        Text("Runtime").font(.caption).foregroundColor(.secondary)
                        Spacer();Button("Choose…"){keyer.chooseDirectory(true)}.disabled(keyer.running)
                    }
                    Text(keyer.runtime.path).font(.caption).lineLimit(2)
                    if !keyer.hasRuntime {
                        Text("First use downloads the public model/runtime and FFmpeg into this folder (at least 15 GiB of free disk for fresh setup). No paid software or global installation.").font(.caption).foregroundColor(.secondary)
                    }
                    Button(keyer.hasRuntime ? "Install or repair runtime" : "Install free runtime",action:keyer.installRuntime).disabled(keyer.running)
                }.frame(minWidth:290,idealWidth:300,maxWidth:340)
                    .onDrop(of:[UTType.fileURL.identifier],isTargeted:$dropActive) { providers in
                        for item in providers {
                            _ = item.loadObject(ofClass:URL.self) { object,_ in
                                if let url=object {DispatchQueue.main.async{keyer.add([url])}}
                            }
                        };return true
                    }
                VStack(alignment:.leading,spacing:12) {
                    Text("Key settings").font(.headline)
                    Picker("Screen",selection:$keyer.screen) {Text("Green").tag("green");Text("Blue").tag("blue")}.pickerStyle(.segmented)
                    HStack {Text("Despill");Slider(value:$keyer.despill,in:0...1);Text("\(Int(keyer.despill*100))%").monospacedDigit()}
                    Picker("Engine",selection:$keyer.backend) {Text("Auto").tag("auto");Text("MLX").tag("mlx");Text("Metal (MPS)").tag("mps");Text("CPU (experimental)").tag("cpu")}
                    Picker("Precision",selection:$keyer.precision) {Text("Auto").tag("auto");Text("FP16").tag("fp16");Text("FP32").tag("fp32");Text("Q8").tag("q8")}
                    Picker("Output format",selection:$keyer.format) {Text("ProRes + preview").tag("video");Text("16-bit PNG").tag("png");Text("OpenEXR").tag("exr")}
                    Picker("Temporal window",selection:$keyer.window) {Text("1 frame").tag(1);Text("4 frames").tag(4);Text("8 frames (MPS)").tag(8);Text("16 frames (MPS)").tag(16)}
                    HStack {Button("First-frame matte…",action:keyer.chooseHint).disabled(keyer.running || keyer.clips.count>1);if let hint=keyer.hint {Text(hint.lastPathComponent).font(.caption).lineLimit(1); Button("Clear"){keyer.hint=nil}}}
                    Picker("Worker limit",selection:$keyer.jobs) {Text("Auto (memory aware)").tag(0);Text("1").tag(1);Text("2 (if safe)").tag(2);Text("4 (if safe)").tag(4)}
                    Text("Alpha, checker preview and transparent cutout. Audio is not included; original clips remain intact.").font(.caption).foregroundColor(.secondary)
                    HStack {
                        Button("Start keying",action:keyer.start).keyboardShortcut(.defaultAction).disabled(keyer.running || keyer.clips.isEmpty || !keyer.hasRuntime)
                        Button("Cancel",action:keyer.stop).disabled(!keyer.running)
                        Spacer()
                        Button("Open output"){NSWorkspace.shared.open(keyer.lastFolder ?? keyer.output)}
                    }
                    if let player=player {VideoPlayer(player:player).frame(minHeight:125,maxHeight:185)}
                }.frame(minWidth:350)
            }
            Divider()
            Text("Processing log").font(.headline)
            ScrollView {Text(keyer.log.isEmpty ? "Waiting for a job." : keyer.log).font(.system(.caption,design:.monospaced)).frame(maxWidth:.infinity,alignment:.leading).textSelection(.enabled)}.frame(minHeight:130,maxHeight:.infinity)
        }.padding(20)
        .frame(minWidth:730,minHeight:540)
        .onChange(of:keyer.preview) { url in
            if let u=url {player=AVPlayer(url:u)}
        }
    }
}

@main struct CorridorKeyMacApp: App {
    var body:some Scene {WindowGroup {ContentView()}}
}
