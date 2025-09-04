export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="uk">
      <body
        style={{
          fontFamily: "system-ui, sans-serif",
          padding: 24,
          maxWidth: 900,
          margin: "0 auto",
        }}
      >
        <h1>FaceID PoC</h1>
        {children}
      </body>
    </html>
  );
}
