import { useState, useSyncExternalStore } from "react";
import { Candidates } from "./components/Candidates.js";
import { Composer } from "./components/Composer.js";
import { Footer, Navbar } from "./components/Chrome.js";
import { Controls } from "./components/Controls.js";
import { Sidebar } from "./components/Sidebar.js";
import { Stats } from "./components/Stats.js";
import { Transcript } from "./components/Transcript.js";
import { Session } from "./session.js";

export function App({ session }: { session: Session }) {
    const view = useSyncExternalStore(session.subscribe, session.getSnapshot, session.getSnapshot);
    const [historyOpen, setHistoryOpen] = useState(false);
    const closeHistory = () => setHistoryOpen(false);
    const newChat = () => {
        session.newChat();
        closeHistory();
    };
    const openChat = (id: string) => {
        session.openChat(id);
        closeHistory();
    };
    return (
        <div className="shell">
            <Navbar label={view.paramsLabel} />
            <div className="page">
                <main className="stage">
                <Sidebar chats={view.chats} disabled={!view.canReset} onNew={() => session.newChat()} onOpen={id => session.openChat(id)} />
                <Transcript
                    phase={view.phase}
                    loadLabel={view.load.label}
                    loadFraction={view.load.fraction}
                    error={view.error}
                    contextNote={view.contextNote}
                    turns={view.turns}
                    onHover={index => session.hover(index)}
                    onBranch={delta => session.shiftBranch(delta)}
                    canBranch={view.canBranch}
                    webgpuHelp={view.webgpuHelp}
                    chats={view.chats}
                    historyOpen={historyOpen}
                    historyDisabled={!view.canReset}
                    onHistoryToggle={() => setHistoryOpen(open => !open)}
                    onHistoryClose={closeHistory}
                    onNewChat={newChat}
                    onOpenChat={openChat}
                >
                    <Composer disabled={!view.canSend} generating={view.canPause} onSend={text => session.send(text)} onStop={() => session.stop()} />
                </Transcript>
                <Candidates
                    step={view.step}
                    temperature={view.temperature}
                    candidates={view.candidates}
                    sampledLabel={view.sampledLabel}
                    interactive={view.canPause}
                    onChoose={id => session.choose(id)}
                />
                <Controls
                    speed={view.speed}
                    temperature={view.temperature}
                    paused={view.paused}
                    canPause={view.canPause}
                    onSpeed={value => session.setSpeed(value)}
                    onTemperature={value => session.setTemperature(value)}
                    onResample={() => session.resample()}
                    onPause={() => session.togglePause()}
                />
                <Stats
                    tokensPerSecond={view.tokensPerSecond}
                    backendLabel={view.backendLabel}
                    backendTone={view.backendTone}
                    tokenCount={view.tokenCount}
                    maxTokens={view.maxTokens}
                    memoryMb={view.memoryMb}
                />
                </main>
                <Footer />
            </div>
        </div>
    );
}
