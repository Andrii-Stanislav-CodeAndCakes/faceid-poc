// ui/app/layout.tsx
// import "../globals.css";
import Nav from "../components/Nav";

export const metadata = {
  title: "FaceID PoC",
  description: "Face/Emotion/Action PoC",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="uk">
      <body>
        <Nav />
        <main className="container">{children}</main>
      </body>
    </html>
  );
}
