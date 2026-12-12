import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App.js";
import { Session } from "./session.js";
import "./styles.css";

const session = new Session();
const root = document.getElementById("root");
if (root === null)
    throw new Error("root element is missing");
createRoot(root).render(
    <StrictMode>
        <App session={session} />
    </StrictMode>,
);
void session.boot();
